# Deployment Guide (AWS EC2 / Render)

## 1. Prerequisites
- Docker and Docker Compose installed.
- Fraud dataset at `data/creditcard.csv`.
- Open ports: `8000` (API), `8501` (dashboard), `5000` (MLflow optional internal-only).

## 2. Environment Variables
Set these before running containers:

```bash
MLFLOW_TRACKING_URI=http://mlflow:5000
MLFLOW_EXPERIMENT_NAME=fraud_detection_experiments
MLFLOW_REGISTERED_MODEL_NAME=fraud_detection_model
API_HOST=0.0.0.0
API_PORT=8000
DRIFT_THRESHOLD=0.2
PSI_THRESHOLD=0.25
```

## 3. Build and Start
From `fraud_mlops_platform/cloud`:

```bash
docker compose up --build -d
```

## 4. Run Training
From project root:

```bash
python -m src.train
python -m src.evaluate
```

## 5. Validate Services
- API health: `GET http://<host>:8000/health`
- API docs: `http://<host>:8000/docs`
- Dashboard: `http://<host>:8501`
- MLflow UI: `http://<host>:5000`

## AWS EC2 Notes
1. Launch Ubuntu EC2 instance.
2. Install Docker + Docker Compose.
3. Clone repository and place dataset.
4. Configure Security Group:
- Allow 22 (SSH), 8000 (API), 8501 (dashboard).
- Keep 5000 private if possible.
5. Run `docker compose up --build -d`.
6. Put Nginx/ALB in front of API for TLS and routing.

## Render Notes
1. Create three services: API web service, dashboard web service, MLflow private service.
2. Use Docker runtime and project-level env vars.
3. Persist MLflow artifact volume using Render disk.
4. Configure API URL in dashboard env var.

## Production Hardening Checklist
- Use managed DB/object storage for MLflow backend and artifacts.
- Enable auth for API and dashboard.
- Route logs to centralized stack (CloudWatch, ELK, Datadog).
- Add CI/CD for model retraining and rolling deploy.
- Add autoscaling policy for API containers.

