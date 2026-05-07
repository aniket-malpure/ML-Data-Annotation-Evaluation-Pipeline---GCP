#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# run_pipeline.sh  —  Local end-to-end pipeline test (mock GCS/BQ)
# Usage: bash scripts/run_pipeline.sh [--n-records 200]
# ─────────────────────────────────────────────────────────────
set -euo pipefail

N_RECORDS="${1:-100}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

echo "==================================================="
echo " ML Annotation Pipeline — Local End-to-End Test"
echo " Records: $N_RECORDS"
echo "==================================================="
echo ""

# 1. Run unit tests
echo "[Step 1] Running unit tests..."
pytest tests/ -v --tb=short -q
echo "  ✓ All tests passed"
echo ""

# 2. Generate sample sensor logs
echo "[Step 2] Generating $N_RECORDS sample sensor logs..."
python - <<EOF
import json, random, sys
from datetime import datetime, timezone
from pathlib import Path

n = int("$N_RECORDS")
event_types = ["proximity_alert", "velocity_change", "lane_crossing",
               "object_approach", "stop_event", "acceleration"]
records = []
for i in range(n):
    records.append({
        "sensor_id": f"sensor_{random.randint(1, 20):03d}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": random.choice(event_types),
        "x": round(random.uniform(-50.0, 50.0), 4),
        "y": round(random.uniform(-50.0, 50.0), 4),
        "z": round(random.uniform(0.0, 5.0), 4),
        "velocity": round(random.uniform(0.0, 30.0), 4),
        "confidence_raw": round(random.uniform(0.5, 1.0), 4),
    })

Path("/tmp/sample_sensor_logs.jsonl").write_text(
    "\n".join(json.dumps(r) for r in records)
)
print(f"  Generated {n} records → /tmp/sample_sensor_logs.jsonl")
EOF
echo ""

# 3. Run ingestion (dry-run: validate schema only, no GCS write)
echo "[Step 3] Validating sensor log schema (dry-run)..."
python - <<EOF
from pathlib import Path
from src.ingestion.gcs_ingester import SensorLogIngester, SensorLogRecord
import json

lines = Path("/tmp/sample_sensor_logs.jsonl").read_text().splitlines()
valid, invalid = 0, 0
for line in lines:
    try:
        obj = json.loads(line)
        SensorLogRecord(**obj)
        valid += 1
    except Exception as e:
        invalid += 1

print(f"  Schema validation: {valid} valid, {invalid} invalid")
assert invalid == 0, f"Schema validation failed: {invalid} invalid records"
EOF
echo ""

# 4. Run annotation (mock labeler, no GCS)
echo "[Step 4] Running SOTA ML annotation (mock mode)..."
python - <<EOF
import json
from pathlib import Path
from src.annotation.sota_labeler import SOTALabeler

lines = Path("/tmp/sample_sensor_logs.jsonl").read_text().splitlines()
records = [json.loads(l) for l in lines]

labeler = SOTALabeler(
    model_name="mock",
    candidate_labels=["pedestrian", "vehicle", "cyclist", "road_marking", "traffic_sign", "unclear"],
    confidence_threshold=0.75,
)
results = labeler.label_batch(records)
stats = labeler.summary_stats(results)

print(f"  Total records   : {stats['total']}")
print(f"  Auto-labeled    : {stats['auto_labeled']}")
print(f"  Human review    : {stats['requires_human_review']}")
print(f"  Review rate     : {stats['human_review_rate']:.1%}")
print(f"  Mean confidence : {stats['mean_confidence']:.4f}")
print(f"  P10 confidence  : {stats['p10_confidence']:.4f}")
print(f"  Label distribution: {stats['label_distribution']}")
EOF
echo ""

echo "==================================================="
echo " ✓ Local pipeline run complete"
echo ""
echo " To run against real GCP:"
echo "   1. Set up .env with your GCP_PROJECT_ID + GCS_BUCKET_NAME"
echo "   2. bash scripts/setup_gcp.sh"
echo "   3. airflow dags trigger ml_annotation_pipeline"
echo "==================================================="
