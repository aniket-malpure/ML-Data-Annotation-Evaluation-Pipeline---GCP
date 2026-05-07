# ML Data Annotation & Evaluation Pipeline — GCP

A production-grade, end-to-end ML data infrastructure pipeline that ingests raw sensor logs into Google Cloud Storage (GCS), runs SOTA ML-based auto-labeling, stores structured annotation outputs, tracks evaluation metrics in BigQuery, and orchestrates all workflows via Apache Airflow.

---

## Architecture Overview

```
Sensor Logs (raw)
        │
        ▼
[GCS Ingestion Layer]  ──────────────────────────────────────────────────┐
  Raw logs → GCS bucket (bronze/)                                        │
        │                                                                 │
        ▼                                                                 │
[Annotation Engine]                                                       │
  SOTA ML Auto-Labeler (Zero-Shot + Confidence Thresholding)             │
  Human-in-the-loop fallback for low-confidence samples                  │
        │                                                                 │
        ▼                                                                 │
[GCS Labeled Store]                                                       │
  Structured Parquet outputs → GCS (silver/)                             │
        │                                                                 │
        ▼                                                                 │
[BigQuery Evaluation Metrics Store]  ◄───────────────────────────────────┘
  annotation_metrics table                                               
  annotation_sla_log table                                               
  model_regression_analysis table                                        
        │
        ▼
[SLA Monitor + Alerting]
  Quality SLA tracking, regression detection, Cloud Monitoring alerts
        │
        ▼
[Airflow DAG Orchestration]
  Full pipeline scheduling, retry logic, dependency management
```

---

## Project Structure

```
ml-annotation-pipeline-gcp/
├── README.md
├── requirements.txt
├── .env.example
├── config/
│   └── config.yaml                    # All environment config
├── dags/
│   └── annotation_pipeline_dag.py     # Airflow DAG (full pipeline)
├── src/
│   ├── ingestion/
│   │   └── gcs_ingester.py            # Sensor log → GCS ingestion
│   ├── annotation/
│   │   ├── label_generator.py         # Annotation orchestrator
│   │   └── sota_labeler.py            # SOTA ML auto-labeler
│   ├── evaluation/
│   │   ├── metrics_store.py           # BigQuery metrics writer
│   │   └── regression_analyzer.py     # Cross-iteration regression analysis
│   ├── monitoring/
│   │   └── sla_monitor.py             # SLA tracking + alerting
│   └── utils/
│       ├── gcs_utils.py               # GCS helpers
│       └── bigquery_utils.py          # BigQuery helpers
├── schema/
│   ├── sensor_log_schema.json         # Raw log JSON schema
│   └── bigquery_schema.json           # BigQuery table schemas
├── tests/
│   ├── test_ingestion.py
│   ├── test_annotation.py
│   └── test_evaluation.py
├── terraform/
│   ├── main.tf                        # GCS + BigQuery + IAM provisioning
│   ├── variables.tf
│   └── outputs.tf
└── scripts/
    ├── setup_gcp.sh                   # Bootstrap GCP resources
    └── run_pipeline.sh                # Local end-to-end test runner
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Cloud | GCP (GCS, BigQuery, Cloud Monitoring, Cloud Logging) |
| Language | Python 3.10+ |
| Orchestration | Apache Airflow 2.7+ |
| ML Labeling | HuggingFace Transformers (Zero-Shot Classification), scikit-learn |
| Data Format | Parquet (GCS), JSON (raw logs) |
| Infra-as-Code | Terraform |
| Testing | pytest |
| Monitoring | Google Cloud Monitoring + Python alerting |

---

## Quickstart

### 1. Prerequisites

```bash
pip install -r requirements.txt
gcloud auth application-default login
```

### 2. Configure environment

```bash
cp .env.example .env
# Fill in your GCP_PROJECT_ID, GCS_BUCKET, BQ_DATASET etc.
```

### 3. Bootstrap GCP resources (Terraform)

```bash
cd terraform
terraform init
terraform apply -var-file="terraform.tfvars"
```

### 4. Run the pipeline locally

```bash
bash scripts/run_pipeline.sh
```

### 5. Deploy Airflow DAG

```bash
cp dags/annotation_pipeline_dag.py $AIRFLOW_HOME/dags/
airflow dags trigger ml_annotation_pipeline
```

---

## Key Metrics Tracked

- **Annotation throughput** — records labeled per run
- **Auto-label confidence distribution** — mean, p10, p90
- **Human-review fallback rate** — % samples below confidence threshold
- **SLA compliance** — freshness SLA (time since last successful run)
- **Regression score** — model-level accuracy drift across iterations
- **Pipeline reliability** — success/failure rate, last run status

---

## Annotation Quality SLA Thresholds

| Metric | SLA Target |
|---|---|
| Confidence (mean) | ≥ 0.75 |
| Human review rate | ≤ 20% |
| Pipeline freshness | ≤ 6 hours |
| Annotation coverage | ≥ 95% of ingested records |

---

## Author

**Aniket Malpure** — aniketmalpure23@gmail.com
M.S. Applied Data Science, University of Florida
