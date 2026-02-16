# Fraud MLOps Platform

Production-grade cloud-native MLOps system for real-time credit card fraud detection with:
- Automated data pipeline
- Multi-model training and model selection
- MLflow experiment tracking and registry
- FastAPI online inference
- Streamlit operator dashboard
- Drift monitoring and alerting
- Docker-based deployment

## Project Structure

```text
fraud_mlops_platform/
│
├── data/
├── models/
├── src/
│   ├── data_ingestion.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── config.py
│
├── api/
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── mlops/
│   ├── experiment_tracking.py
│   ├── model_registry.py
│   └── monitoring.py
│
├── cloud/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── deployment_guide.md
│   └── architecture.md
│
├── logs/
├── requirements.txt
└── README.md
```

## Architecture

User -> Load Balancer -> FastAPI (Docker) -> Model  
FastAPI -> MLflow  
FastAPI -> Logs & Monitoring

Detailed design: `cloud/architecture.md`

## Dataset

Use the **Credit Card Fraud Detection** CSV and place it at:

`data/creditcard.csv`

Required columns:
- `Time`, `V1` ... `V28`, `Amount`, `Class`

## Setup (Local)

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train and register best model:

```bash
python -m src.train
```

Or run the full pipeline in one step:

```bash
python -m src.run_all
```

4. Run evaluation and generate artifacts:

```bash
python -m src.evaluate
```

5. Start API:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

6. Start dashboard:

```bash
streamlit run dashboard/app.py --server.port 8501
```

## Data Pipeline

Implemented in `src/preprocess.py`:
- Load dataset from `data/creditcard.csv`
- Stratified train/test split
- Feature scaling with `StandardScaler`
- Class imbalance handling with `SMOTE`
- Save processed train/test CSVs
- Save training reference feature stats for drift monitoring

Outputs:
- `data/train_processed.csv`
- `data/test_processed.csv`
- `models/feature_reference.json`

## Training and Experiment Tracking

Implemented in `src/train.py` with MLflow:
- Models trained:
  - Logistic Regression
  - Random Forest
  - XGBoost
- For each run:
  - Log parameters
  - Log Precision, Recall, F1, ROC-AUC
  - Log model artifact
- Select best model by ROC-AUC
- Register best model to MLflow Model Registry and promote to Production
- Save local best model:
  - `models/best_model.joblib`
- Save leaderboard:
  - `models/leaderboard.json`

## Evaluation

Implemented in `src/evaluate.py`:
- Confusion matrix plot
- ROC curve plot
- Feature importance plot (tree models)
- SHAP summary plot
- Classification report JSON

Outputs in:
- `models/evaluation/`

## Real-Time Inference API

Implemented in `api/main.py`.

Endpoints:
- `GET /health`
- `POST /predict`

`POST /predict` returns:
- `prediction` (0/1)
- `fraud_probability` (0-1)
- `risk_level` (`LOW`/`MEDIUM`/`HIGH`)
- `drift_alert` (true/false)
- `drift_ratio`

Logs:
- Request/response logs: `logs/api_requests.log`
- Monitoring logs: `logs/monitoring.log`

### Sample Request

```json
{
  "Time": 0.0,
  "V1": 0.0,
  "V2": 0.0,
  "V3": 0.0,
  "V4": 0.0,
  "V5": 0.0,
  "V6": 0.0,
  "V7": 0.0,
  "V8": 0.0,
  "V9": 0.0,
  "V10": 0.0,
  "V11": 0.0,
  "V12": 0.0,
  "V13": 0.0,
  "V14": 0.0,
  "V15": 0.0,
  "V16": 0.0,
  "V17": 0.0,
  "V18": 0.0,
  "V19": 0.0,
  "V20": 0.0,
  "V21": 0.0,
  "V22": 0.0,
  "V23": 0.0,
  "V24": 0.0,
  "V25": 0.0,
  "V26": 0.0,
  "V27": 0.0,
  "V28": 0.0,
  "Amount": 100.0
}
```

## Dashboard

Implemented in `dashboard/app.py`:
- Transaction input form
- Real-time prediction via API
- SHAP explanation
- Model performance table
- Prediction statistics from monitoring logs

Access dashboard:
- `http://localhost:8501`

## Monitoring

Implemented in `mlops/monitoring.py`:
- Prediction distribution logging
- Drift detection with KS test against training feature reference
- Drift alert when drift ratio exceeds threshold

Configurable via env vars:
- `DRIFT_THRESHOLD`
- `PSI_THRESHOLD`

## Docker

Run all services:

```bash
cd cloud
docker compose up --build
```

Services:
- API: `http://localhost:8000`
- Dashboard: `http://localhost:8501`
- MLflow UI: `http://localhost:5000`

## Cloud Deployment

See:
- `cloud/deployment_guide.md`
- `cloud/architecture.md`

Includes:
- AWS EC2 deployment steps
- Render deployment guidance
- Env var and container runtime instructions

## Production Practices Included

- Centralized configuration (`src/config.py`)
- Structured logging
- Modular codebase
- Error handling in API and pipelines
- Experiment tracking and model registry
- Basic drift monitoring
- Containerized services

## Suggested Next Enhancements

1. Add CI/CD (GitHub Actions) for train/test/deploy automation.
2. Replace local MLflow artifact store with S3 + RDS backend.
3. Add API authentication and request schema versioning.
4. Add Prometheus metrics and alert routing (PagerDuty/Slack).
