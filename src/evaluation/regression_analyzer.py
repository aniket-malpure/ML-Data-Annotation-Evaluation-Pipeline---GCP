"""
Regression Analyzer
───────────────────
Pulls historical annotation metrics from BigQuery and computes
regression scores across model iterations. Intended to run as a
standalone step after each annotation run or on a scheduled basis.

Outputs:
  - Per-metric drift summary (tabular)
  - Regression flag with severity (INFO / WARNING / CRITICAL)
  - Optional: BigQuery write via MetricsStore
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.bigquery_utils import BigQueryClient


class RegressionSeverity(str, Enum):
    NONE = "NONE"
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class MetricTrend:
    metric: str
    values: list[float]
    run_ids: list[str]
    slope: float               # linear regression slope (positive = improving or worsening)
    mean: float
    std: float
    latest: float
    trend_direction: str       # "improving" | "stable" | "degrading"
    severity: RegressionSeverity


class RegressionAnalyzer:
    """
    Fetches annotation metric history from BigQuery and runs
    trend + regression detection across N recent runs.
    """

    METRIC_CONFIG = {
        "mean_confidence": {
            "higher_is_better": True,
            "warning_threshold_pct": 3.0,
            "critical_threshold_pct": 8.0,
        },
        "p10_confidence": {
            "higher_is_better": True,
            "warning_threshold_pct": 5.0,
            "critical_threshold_pct": 12.0,
        },
        "human_review_rate": {
            "higher_is_better": False,
            "warning_threshold_pct": 5.0,
            "critical_threshold_pct": 15.0,
        },
    }

    def __init__(self, bq_client: BigQueryClient, annotation_table: str = "annotation_metrics"):
        self.bq = bq_client
        self.annotation_table = annotation_table

    # ------------------------------------------------------------------ #

    def analyze_recent_runs(self, n_runs: int = 10) -> list[MetricTrend]:
        """
        Pull the last N annotation runs and compute trend + regression
        analysis for each tracked metric.
        """
        df = self._fetch_recent_metrics(n_runs)
        if df.empty:
            logger.warning("No historical annotation metrics found — skipping regression analysis")
            return []

        trends = []
        for metric, cfg in self.METRIC_CONFIG.items():
            if metric not in df.columns:
                continue
            series = df[metric].values.astype(float)
            run_ids = df["run_id"].tolist()

            slope = self._compute_slope(series)
            mean = float(np.mean(series))
            std = float(np.std(series))
            latest = float(series[-1]) if len(series) > 0 else 0.0

            trend_dir, severity = self._classify_trend(
                slope, latest, mean, cfg["higher_is_better"],
                cfg["warning_threshold_pct"], cfg["critical_threshold_pct"],
            )

            trends.append(MetricTrend(
                metric=metric,
                values=series.tolist(),
                run_ids=run_ids,
                slope=round(slope, 6),
                mean=round(mean, 4),
                std=round(std, 4),
                latest=round(latest, 4),
                trend_direction=trend_dir,
                severity=severity,
            ))

        self._log_summary(trends)
        return trends

    # ------------------------------------------------------------------ #

    def _fetch_recent_metrics(self, n: int) -> pd.DataFrame:
        sql = f"""
            SELECT run_id, mean_confidence, p10_confidence, human_review_rate, recorded_at
            FROM `{self.bq.project_id}.{self.bq.dataset}.{self.annotation_table}`
            ORDER BY recorded_at ASC
            LIMIT {n}
        """
        return self.bq.query_to_dataframe(sql)

    @staticmethod
    def _compute_slope(values: np.ndarray) -> float:
        """Linear regression slope over index positions."""
        if len(values) < 2:
            return 0.0
        x = np.arange(len(values))
        coeffs = np.polyfit(x, values, 1)
        return float(coeffs[0])

    @staticmethod
    def _classify_trend(
        slope: float,
        latest: float,
        mean: float,
        higher_is_better: bool,
        warning_pct: float,
        critical_pct: float,
    ) -> tuple[str, RegressionSeverity]:
        if mean == 0:
            return "stable", RegressionSeverity.NONE

        pct_from_mean = abs((latest - mean) / mean) * 100
        is_adverse = (slope < 0 and higher_is_better) or (slope > 0 and not higher_is_better)

        if not is_adverse:
            trend = "improving" if abs(slope) > 1e-5 else "stable"
            return trend, RegressionSeverity.NONE

        if pct_from_mean >= critical_pct:
            return "degrading", RegressionSeverity.CRITICAL
        elif pct_from_mean >= warning_pct:
            return "degrading", RegressionSeverity.WARNING
        else:
            return "degrading", RegressionSeverity.INFO

    @staticmethod
    def _log_summary(trends: list[MetricTrend]) -> None:
        logger.info("=" * 60)
        logger.info("REGRESSION ANALYSIS SUMMARY")
        logger.info("=" * 60)
        for t in trends:
            flag = "⚠️" if t.severity in (RegressionSeverity.WARNING, RegressionSeverity.CRITICAL) else "✓"
            logger.info(
                f"{flag} {t.metric:<30} latest={t.latest:.4f}  "
                f"mean={t.mean:.4f}  slope={t.slope:+.6f}  "
                f"trend={t.trend_direction}  severity={t.severity.value}"
            )
        logger.info("=" * 60)
