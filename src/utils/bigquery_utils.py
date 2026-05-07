"""
BigQuery utility helpers — table creation, streaming inserts, and queries.
"""
from __future__ import annotations

import os
from typing import Any

import pandas as pd
from google.cloud import bigquery
from google.cloud.bigquery import SchemaField
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential


class BigQueryClient:
    """Thin wrapper around google-cloud-bigquery for the annotation pipeline."""

    def __init__(self, project_id: str | None = None, dataset: str = "ml_annotation_metrics"):
        self.project_id = project_id or os.environ["GCP_PROJECT_ID"]
        self.dataset = dataset
        self.client = bigquery.Client(project=self.project_id)
        self._ensure_dataset_exists()
        logger.info(f"BigQueryClient initialised → {self.project_id}.{self.dataset}")

    # ------------------------------------------------------------------ #
    #  Dataset / Table management                                          #
    # ------------------------------------------------------------------ #

    def _ensure_dataset_exists(self) -> None:
        dataset_ref = bigquery.Dataset(f"{self.project_id}.{self.dataset}")
        dataset_ref.location = "US"
        self.client.create_dataset(dataset_ref, exists_ok=True)

    def create_table_if_not_exists(self, table_name: str, schema: list[SchemaField],
                                   partition_field: str | None = None) -> bigquery.Table:
        table_id = f"{self.project_id}.{self.dataset}.{table_name}"
        table = bigquery.Table(table_id, schema=schema)

        if partition_field:
            table.time_partitioning = bigquery.TimePartitioning(
                type_=bigquery.TimePartitioningType.DAY,
                field=partition_field,
            )

        table = self.client.create_table(table, exists_ok=True)
        logger.info(f"Table ready: {table_id}")
        return table

    # ------------------------------------------------------------------ #
    #  Writes                                                              #
    # ------------------------------------------------------------------ #

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def insert_rows(self, table_name: str, rows: list[dict[str, Any]]) -> None:
        """Streaming insert a list of row dicts into a BigQuery table."""
        table_id = f"{self.project_id}.{self.dataset}.{table_name}"
        errors = self.client.insert_rows_json(table_id, rows)
        if errors:
            logger.error(f"BigQuery insert errors: {errors}")
            raise RuntimeError(f"BigQuery streaming insert failed: {errors}")
        logger.debug(f"Inserted {len(rows)} rows → {table_id}")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def load_dataframe(self, table_name: str, df: pd.DataFrame,
                       write_disposition: str = "WRITE_APPEND") -> None:
        """Load a Pandas DataFrame into BigQuery via load job."""
        table_id = f"{self.project_id}.{self.dataset}.{table_name}"
        job_config = bigquery.LoadJobConfig(
            write_disposition=write_disposition,
            autodetect=True,
        )
        job = self.client.load_table_from_dataframe(df, table_id, job_config=job_config)
        job.result()  # wait for completion
        logger.info(f"Loaded {len(df):,} rows → {table_id}")

    # ------------------------------------------------------------------ #
    #  Reads                                                               #
    # ------------------------------------------------------------------ #

    def query_to_dataframe(self, sql: str) -> pd.DataFrame:
        logger.debug(f"Running BQ query: {sql[:120]}...")
        return self.client.query(sql).to_dataframe()

    def table_row_count(self, table_name: str) -> int:
        sql = f"SELECT COUNT(*) as cnt FROM `{self.project_id}.{self.dataset}.{table_name}`"
        df = self.query_to_dataframe(sql)
        return int(df["cnt"].iloc[0])
