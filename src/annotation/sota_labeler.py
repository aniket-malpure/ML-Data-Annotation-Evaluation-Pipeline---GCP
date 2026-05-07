"""
SOTA ML Auto-Labeler
────────────────────
Uses a zero-shot classification model (facebook/bart-large-mnli by default)
to automatically assign structured labels to sensor log records.

Records below the confidence threshold are flagged for human review.
Records above the threshold receive an auto-label and a confidence score.

This implements the "Scale data annotation labels with applied SOTA ML techniques"
bullet from the project spec.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from loguru import logger

try:
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers not installed — falling back to mock labeler")


# ── Output dataclass ──────────────────────────────────────────────────────── #

@dataclass
class LabelResult:
    record_id: str
    predicted_label: str
    confidence: float
    all_scores: dict[str, float]
    requires_human_review: bool
    model_name: str
    latency_ms: float
    raw_text: str = ""


# ── Labeler ───────────────────────────────────────────────────────────────── #

class SOTALabeler:
    """
    Zero-shot classification labeler backed by HuggingFace Transformers.

    For sensor log records, we construct a natural-language hypothesis from
    structured fields and classify against the candidate label set.
    This approach avoids the need for task-specific fine-tuning data.
    """

    DEFAULT_LABELS = [
        "object_detected",
        "pedestrian",
        "vehicle",
        "cyclist",
        "road_marking",
        "traffic_sign",
        "unclear",
    ]

    def __init__(
        self,
        model_name: str = "facebook/bart-large-mnli",
        candidate_labels: list[str] | None = None,
        confidence_threshold: float = 0.75,
        device: str = "cpu",
        batch_size: int = 64,
    ):
        self.model_name = model_name
        self.candidate_labels = candidate_labels or self.DEFAULT_LABELS
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.batch_size = batch_size

        self._classifier = self._load_model()
        logger.info(
            f"SOTALabeler ready | model={model_name} "
            f"labels={self.candidate_labels} "
            f"threshold={confidence_threshold}"
        )

    # ------------------------------------------------------------------ #

    def _load_model(self):
        if not TRANSFORMERS_AVAILABLE:
            logger.warning("Using MockClassifier (install transformers for real model)")
            return _MockClassifier(self.candidate_labels)

        try:
            classifier = hf_pipeline(
                "zero-shot-classification",
                model=self.model_name,
                device=0 if self.device == "cuda" else -1,
            )
            logger.info(f"Loaded HuggingFace model: {self.model_name}")
            return classifier
        except Exception as exc:
            logger.error(f"Model load failed ({exc}), falling back to mock")
            return _MockClassifier(self.candidate_labels)

    # ------------------------------------------------------------------ #

    def label_record(self, record: dict) -> LabelResult:
        """Label a single sensor log record."""
        text = self._record_to_text(record)
        t0 = time.perf_counter()
        result = self._classifier(text, self.candidate_labels)
        latency_ms = (time.perf_counter() - t0) * 1000

        scores = dict(zip(result["labels"], result["scores"]))
        top_label = result["labels"][0]
        top_score = result["scores"][0]

        return LabelResult(
            record_id=record.get("sensor_id", "unknown"),
            predicted_label=top_label,
            confidence=round(top_score, 4),
            all_scores={k: round(v, 4) for k, v in scores.items()},
            requires_human_review=top_score < self.confidence_threshold,
            model_name=self.model_name,
            latency_ms=round(latency_ms, 2),
            raw_text=text,
        )

    def label_batch(self, records: list[dict]) -> list[LabelResult]:
        """Label a batch of sensor log records."""
        if not records:
            return []

        texts = [self._record_to_text(r) for r in records]
        results: list[LabelResult] = []

        for i in range(0, len(texts), self.batch_size):
            chunk_texts = texts[i : i + self.batch_size]
            chunk_records = records[i : i + self.batch_size]

            t0 = time.perf_counter()
            raw_results = self._classifier(chunk_texts, self.candidate_labels)
            latency_ms = (time.perf_counter() - t0) * 1000 / len(chunk_texts)

            # transformers returns a list when input is a list
            if isinstance(raw_results, dict):
                raw_results = [raw_results]

            for record, raw in zip(chunk_records, raw_results):
                scores = dict(zip(raw["labels"], raw["scores"]))
                top_label = raw["labels"][0]
                top_score = raw["scores"][0]

                results.append(LabelResult(
                    record_id=record.get("sensor_id", "unknown"),
                    predicted_label=top_label,
                    confidence=round(top_score, 4),
                    all_scores={k: round(v, 4) for k, v in scores.items()},
                    requires_human_review=top_score < self.confidence_threshold,
                    model_name=self.model_name,
                    latency_ms=round(latency_ms, 2),
                    raw_text=self._record_to_text(record),
                ))

            logger.debug(f"Labeled batch {i//self.batch_size}: {len(chunk_texts)} records")

        auto = sum(1 for r in results if not r.requires_human_review)
        review = len(results) - auto
        logger.info(f"Batch labeling done: {auto} auto-labeled, {review} → human review")
        return results

    # ------------------------------------------------------------------ #

    @staticmethod
    def _record_to_text(record: dict) -> str:
        """
        Convert a structured sensor log record into a natural-language string
        suitable for zero-shot classification.
        """
        parts = [f"Sensor {record.get('sensor_id', 'unknown')}"]
        if et := record.get("event_type"):
            parts.append(f"detected event type {et}")
        x = record.get("x", 0)
        y = record.get("y", 0)
        z = record.get("z")
        if z is not None:
            parts.append(f"at coordinates ({x:.2f}, {y:.2f}, {z:.2f})")
        else:
            parts.append(f"at coordinates ({x:.2f}, {y:.2f})")
        if v := record.get("velocity"):
            parts.append(f"moving at velocity {v:.2f}")
        return ". ".join(parts) + "."

    # ------------------------------------------------------------------ #

    def summary_stats(self, results: list[LabelResult]) -> dict:
        """Compute summary statistics across a batch of label results."""
        if not results:
            return {}
        confidences = [r.confidence for r in results]
        return {
            "total": len(results),
            "auto_labeled": sum(1 for r in results if not r.requires_human_review),
            "requires_human_review": sum(1 for r in results if r.requires_human_review),
            "human_review_rate": round(
                sum(1 for r in results if r.requires_human_review) / len(results), 4
            ),
            "mean_confidence": round(float(np.mean(confidences)), 4),
            "p10_confidence": round(float(np.percentile(confidences, 10)), 4),
            "p90_confidence": round(float(np.percentile(confidences, 90)), 4),
            "label_distribution": {
                label: sum(1 for r in results if r.predicted_label == label)
                for label in set(r.predicted_label for r in results)
            },
        }


# ── Mock fallback (no GPU / transformers) ────────────────────────────────── #

class _MockClassifier:
    """Deterministic mock that mimics HuggingFace pipeline output format."""

    def __init__(self, labels: list[str]):
        self.labels = labels

    def __call__(self, texts, candidate_labels, **kwargs):
        import hashlib
        if isinstance(texts, str):
            texts = [texts]

        results = []
        for text in texts:
            # Deterministic but varied scores based on text hash
            seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % 10_000
            rng = np.random.default_rng(seed)
            raw = rng.dirichlet(np.ones(len(candidate_labels)) * 2)
            sorted_idx = np.argsort(raw)[::-1]
            results.append({
                "sequence": text,
                "labels": [candidate_labels[i] for i in sorted_idx],
                "scores": [float(raw[i]) for i in sorted_idx],
            })
        return results if len(results) > 1 else results[0]
