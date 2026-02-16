# Cloud-Native Fraud Detection Architecture

## High-Level Flow
User -> Load Balancer -> FastAPI Service (Docker) -> Best Model  
FastAPI -> MLflow Tracking + Registry  
FastAPI -> Logs + Monitoring + Drift Detection

## Components
1. **Load Balancer**
- Public entry point for inference traffic.
- Handles TLS termination and routing to API containers.

2. **FastAPI Inference Service**
- Hosts `/health` and `/predict`.
- Loads best model at startup from `models/best_model.joblib` (or MLflow registry path by extension).
- Returns prediction, fraud probability, and risk level.
- Writes request/response logs for auditability.

3. **MLflow Server**
- Tracks experiments and metrics.
- Stores model artifacts.
- Registers model versions and assigns production alias/stage.

4. **Monitoring Layer**
- Logs prediction distribution (count, average probability, high-risk ratio).
- Performs drift checks using KS-statistic against training reference statistics.
- Raises drift alert when drift ratio crosses configured threshold.

5. **Dashboard (Streamlit)**
- Operator UI for real-time scoring.
- Displays metrics and monitoring logs.
- Shows SHAP-based local explanation for transparency.

## Runtime Topology (Docker Compose)
- `mlflow`: tracking + registry.
- `api`: online inference and monitoring hooks.
- `dashboard`: business and ops-facing UI.

## Data and Model Lifecycle
1. Ingest `creditcard.csv`.
2. Preprocess (scaling + stratified split + SMOTE).
3. Train Logistic Regression, Random Forest, and XGBoost.
4. Track each run in MLflow.
5. Select best model by ROC-AUC.
6. Register and promote best model to Production in MLflow.
7. Serve predictions through FastAPI.
8. Monitor live data drift and score distribution.

