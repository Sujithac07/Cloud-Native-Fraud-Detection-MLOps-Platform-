# Project Report: Cloud-Native MLOps System for Real-Time Fraud Detection

**Project**: `fraud_mlops_platform`  
**Report Date**: February 16, 2026  
**Authoring Context**: Implemented and validated locally on Windows, served via FastAPI + Streamlit.

## 1. Executive Summary

This project delivers a production-style MLOps platform for real-time fraud detection, including:
- Data ingestion and preprocessing pipeline
- Multi-model training and evaluation
- MLflow experiment tracking and model registry
- Online inference API (FastAPI)
- Interactive operations dashboard (Streamlit)
- Drift monitoring and live prediction telemetry
- Containerization and cloud deployment documentation

The system is modular, cloud-ready, and designed for interview-grade demonstration of ML Engineering + MLOps practices.

## 2. Business Problem

Fraud detection requires:
- Low-latency scoring for incoming transactions
- Robust handling of class imbalance
- Continuous model monitoring and drift visibility
- Repeatable retraining and model version control

This project addresses these requirements end-to-end.

## 3. Architecture Overview

### Logical Flow
User -> Load Balancer -> FastAPI Inference Service -> Model  
Inference Service -> MLflow Tracking/Registry  
Inference Service -> Logs + Drift Monitoring  
Streamlit Dashboard -> FastAPI + Model Metrics + Monitoring Logs

### Core Components
- `src/`: data pipeline, model training, evaluation, prediction utilities
- `mlops/`: experiment tracking, model registry integration, monitoring
- `api/`: real-time and batch prediction APIs
- `dashboard/`: operations and analyst UI
- `cloud/`: Docker and deployment architecture/guides

## 4. Data and Preprocessing Pipeline

### Dataset Used
- File provided by user: `credit_card_fraud_10k.csv` (10,000 rows, 10 columns)
- Target column detected as `is_fraud`

### Pipeline Steps
1. Load dataset
2. Auto-detect and drop ID-like leakage features (e.g., `transaction_id`)
3. Stratified train-test split
4. Feature transformations:
- Numeric: `StandardScaler`
- Categorical: `OneHotEncoder(handle_unknown="ignore")`
5. Handle class imbalance with SMOTE
6. Save artifacts:
- Processed train/test CSV
- Preprocessor object
- Input schema JSON
- Processed feature metadata JSON
- Reference feature stats for drift checks

## 5. Model Training and Selection

### Models Trained
- Logistic Regression
- Random Forest
- XGBoost

### Tracked per run (MLflow)
- Parameters
- Precision
- Recall
- F1
- ROC-AUC
- PR-AUC

### Best Model Selection
- Selection metric: ROC-AUC
- Best model from latest run: **XGBoost**

## 6. Evaluation Results (Latest Run)

From the latest validated run:

- **Class ratio (`is_fraud`)**: ~1.51%
- **Best model**: XGBoost
- **XGBoost metrics**:
  - Precision: `0.9063`
  - Recall: `0.9667`
  - F1: `0.9355`
  - ROC-AUC: `0.9999`
  - PR-AUC: `0.9947`

### Important Interpretation
Near-perfect metrics indicate that this dataset appears highly separable (likely synthetic/easy).  
To improve realism, temporal validation and harder/real-world datasets are recommended.

## 7. Real-Time API Capabilities

Implemented endpoints:
- `GET /health`
- `GET /schema`
- `GET /model/info`
- `GET /metrics/live`
- `POST /predict` (single transaction)
- `POST /predict/batch` (batch transactions; API limit 1000/request)

Operational features:
- Request/response logging
- Prediction event log (`jsonl`)
- Risk level output (`LOW`, `MEDIUM`, `HIGH`)
- Drift and PSI metadata in prediction output

## 8. Dashboard Capabilities

The Streamlit dashboard provides:
- One-time dataset upload persistence (no repeated uploads)
- Auto-fill input (random / legitimate / fraud example rows)
- Single prediction with explainability section
- Batch prediction with automatic chunking (handles >1000 rows)
- Monitoring tab with live window metrics
- Model diagnostics tab with leaderboard and evaluation report

## 9. Monitoring and Drift

Monitoring includes:
- Prediction distribution statistics
- KS-statistic drift checks
- PSI-based drift severity
- Alert flag when drift exceeds threshold

Generated logs:
- `logs/monitoring.log`
- `logs/predictions.jsonl`
- `logs/api_requests.log`

## 10. Issues Encountered and Fixes

1. **Missing dataset path / schema mismatch**
- Fixed by schema-driven preprocessing and input schema artifacts.

2. **Unrealistic perfect-like performance**
- Investigated and mitigated leakage risk by dropping ID-like columns.
- Added PR-AUC and stronger metric context.

3. **SHAP rendering failure (oversized canvas)**
- Replaced fragile rendering path with bounded, safer visualization and fallback behavior.

4. **Batch API 422 for large files**
- Fixed in dashboard by automatic chunking and merge.

5. **Manual input fatigue**
- Added auto-fill controls and persistent dataset workflow.

## 11. Production Readiness Assessment

### Strengths
- Modular architecture
- Automated preprocessing artifacts
- Experiment tracking + registry integration
- Real-time and batch inference
- Monitoring hooks and drift alerts
- Containerization and deployment docs

### Remaining Gaps for Enterprise Deployment
- Authentication/authorization for API and dashboard
- CI/CD pipelines and automated tests
- Managed MLflow backend/artifact store
- Prometheus/OpenTelemetry metrics and alert routing
- Temporal validation and shadow deployments

## 12. Recommended Next Steps

1. Add temporal split and out-of-time evaluation for fraud realism.
2. Add threshold optimization by business KPI (recall at fixed precision).
3. Add API auth and rate limiting.
4. Add CI pipeline (lint, tests, model quality gates).
5. Deploy with managed infrastructure (AWS ECS/EKS + RDS + S3 + ALB).

## 13. Conclusion

The project successfully implements a cloud-native MLOps fraud detection platform with end-to-end lifecycle coverage: data -> training -> tracking -> deployment -> monitoring -> dashboard operations.  
It is functional and demonstrable for AI/ML Engineer and MLOps interview scenarios, with clear extension points to reach enterprise-grade production maturity.

