from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from mlops.monitoring import detect_data_drift, log_prediction_distribution
from src.config import API_CONFIG, PATHS
from src.predict import load_input_schema, load_model, predict_transaction
from src.train import train_and_register_best_model

app = FastAPI(title="Fraud Detection API", version="1.0.0")
model = None
recent_probabilities = []
recent_predictions: List[Dict[str, Any]] = []
prediction_log_path = PATHS.logs_dir / "predictions.jsonl"

PATHS.logs_dir.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(API_CONFIG.log_file),
    ],
)
logger = logging.getLogger("fraud_api")


@app.on_event("startup")
def startup_event() -> None:
    global model
    if not PATHS.best_model_path.exists():
        logger.warning("No trained model found at %s. Triggering training pipeline.", PATHS.best_model_path)
        train_and_register_best_model()
    model = load_model()
    logger.info("Model loaded from %s", PATHS.best_model_path)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/schema")
def schema() -> Dict[str, object]:
    return load_input_schema()


@app.get("/model/info")
def model_info() -> Dict[str, object]:
    payload: Dict[str, object] = {
        "model_path": str(PATHS.best_model_path),
        "schema": load_input_schema(),
    }
    leaderboard_path = PATHS.models_dir / "leaderboard.json"
    if leaderboard_path.exists():
        payload["leaderboard"] = json.loads(leaderboard_path.read_text(encoding="utf-8"))
    return payload


@app.get("/metrics/live")
def metrics_live() -> Dict[str, object]:
    probs = pd.Series(recent_probabilities, dtype=float)
    return {
        "window_size": int(len(probs)),
        "mean_probability": float(probs.mean()) if len(probs) else 0.0,
        "p95_probability": float(probs.quantile(0.95)) if len(probs) else 0.0,
        "high_risk_ratio": float((probs >= 0.8).mean()) if len(probs) else 0.0,
        "recent_predictions": recent_predictions[-20:],
    }


def _store_prediction_event(event: Dict[str, Any]) -> None:
    PATHS.logs_dir.mkdir(parents=True, exist_ok=True)
    with open(prediction_log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def _predict_one(data: Dict[str, Any]) -> Dict[str, Any]:
    global recent_probabilities, recent_predictions
    result = predict_transaction(data, model=model)
    recent_probabilities.append(result["fraud_probability"])
    recent_probabilities = recent_probabilities[-500:]
    pred_stats = log_prediction_distribution(recent_probabilities)

    drift_payload = pd.DataFrame([result["processed_features"]])
    drift_result = detect_data_drift(drift_payload)

    response = {
        "prediction": result["prediction"],
        "fraud_probability": result["fraud_probability"],
        "risk_level": result["risk_level"],
        "drift_alert": drift_result["alert"],
        "drift_ratio": round(float(drift_result["drift_ratio"]), 4),
        "psi_max": round(float(drift_result["psi_max"]), 4),
        "prediction_window_mean_probability": round(float(pred_stats["mean_probability"]), 4),
    }
    event = {
        "event_id": str(uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "request": data,
        "response": response,
    }
    _store_prediction_event(event)
    recent_predictions.append(
        {
            "timestamp_utc": event["timestamp_utc"],
            "probability": response["fraud_probability"],
            "risk_level": response["risk_level"],
            "prediction": response["prediction"],
        }
    )
    recent_predictions = recent_predictions[-500:]
    logger.info("request=%s response=%s", json.dumps(data), json.dumps(response))
    return response


@app.post("/predict")
def predict(payload: Dict[str, Any]) -> Dict[str, object]:
    try:
        data = dict(payload)
        return _predict_one(data)
    except ValueError as exc:
        logger.warning("Invalid request payload: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.post("/predict/batch")
def predict_batch(payload: List[Dict[str, Any]]) -> Dict[str, Any]:
    try:
        if not payload:
            raise ValueError("Batch payload is empty.")
        if len(payload) > 1000:
            raise ValueError("Batch size exceeds limit of 1000.")
        outputs = []
        for row in payload:
            outputs.append(_predict_one(dict(row)))
        probs = pd.Series([o["fraud_probability"] for o in outputs], dtype=float)
        summary = {
            "count": int(len(outputs)),
            "fraud_predicted": int(sum(o["prediction"] for o in outputs)),
            "high_risk_count": int(sum(1 for o in outputs if o["risk_level"] == "HIGH")),
            "avg_probability": float(probs.mean()) if len(probs) else 0.0,
        }
        return {"summary": summary, "predictions": outputs}
    except ValueError as exc:
        logger.warning("Invalid batch request payload: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=API_CONFIG.host, port=API_CONFIG.port)
