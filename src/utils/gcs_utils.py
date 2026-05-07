"""
GCS utility helpers — upload, download, list, and validate objects.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from google.cloud import storage
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential


class GCSClient:
    """Thin wrapper around google-cloud-storage with retry logic and Parquet support."""

    def __init__(self, bucket_name: str, project_id: str | None = None):
        self.bucket_name = bucket_name
        self.client = storage.Client(project=project_id or os.environ["GCP_PROJECT_ID"])
        self.bucket = self.client.bucket(bucket_name)
        logger.info(f"GCSClient initialised → bucket={bucket_name}")

    # ------------------------------------------------------------------ #
    #  Core upload / download                                              #
    # ------------------------------------------------------------------ #

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def upload_bytes(self, data: bytes, gcs_path: str, content_type: str = "application/octet-stream") -> str:
        """Upload raw bytes to GCS. Returns the full gs:// URI."""
        blob = self.bucket.blob(gcs_path)
        blob.upload_from_string(data, content_type=content_type)
        uri = f"gs://{self.bucket_name}/{gcs_path}"
        logger.debug(f"Uploaded {len(data):,} bytes → {uri}")
        return uri

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def upload_json(self, obj: dict | list, gcs_path: str) -> str:
        """Serialise a Python object to JSON and upload."""
        data = json.dumps(obj, default=str).encode("utf-8")
        return self.upload_bytes(data, gcs_path, content_type="application/json")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def upload_dataframe_parquet(self, df: pd.DataFrame, gcs_path: str) -> str:
        """Serialise DataFrame as Parquet and upload to GCS."""
        buf = io.BytesIO()
        table = pa.Table.from_pandas(df)
        pq.write_table(table, buf, compression="snappy")
        buf.seek(0)
        return self.upload_bytes(buf.read(), gcs_path, content_type="application/octet-stream")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def download_bytes(self, gcs_path: str) -> bytes:
        """Download a GCS object as raw bytes."""
        blob = self.bucket.blob(gcs_path)
        return blob.download_as_bytes()

    def download_dataframe_parquet(self, gcs_path: str) -> pd.DataFrame:
        """Download a Parquet object from GCS into a DataFrame."""
        raw = self.download_bytes(gcs_path)
        buf = io.BytesIO(raw)
        return pd.read_parquet(buf)

    # ------------------------------------------------------------------ #
    #  Listing                                                             #
    # ------------------------------------------------------------------ #

    def list_blobs(self, prefix: str, suffix: str = "") -> list[str]:
        """Return GCS paths matching a prefix (and optional suffix)."""
        blobs = self.client.list_blobs(self.bucket_name, prefix=prefix)
        paths = [b.name for b in blobs if b.name.endswith(suffix)]
        logger.debug(f"Listed {len(paths)} blobs under gs://{self.bucket_name}/{prefix}")
        return paths

    def blob_exists(self, gcs_path: str) -> bool:
        return self.bucket.blob(gcs_path).exists()

    # ------------------------------------------------------------------ #
    #  Metadata                                                            #
    # ------------------------------------------------------------------ #

    def get_blob_metadata(self, gcs_path: str) -> dict:
        blob = self.bucket.blob(gcs_path)
        blob.reload()
        return {
            "name": blob.name,
            "size_bytes": blob.size,
            "updated": blob.updated,
            "content_type": blob.content_type,
            "md5_hash": blob.md5_hash,
        }
