from __future__ import annotations

import json
import logging
from typing import Dict, Tuple

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from mlops.experiment_tracking import init_mlflow, log_run
from mlops.model_registry import register_model
from src.config import MLFLOW_CONFIG, PATHS, TRAIN_CONFIG
from src.preprocess import preprocess_data

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

logger = logging.getLogger(__name__)


def _build_models() -> Dict[str, object]:
    models = {
        "logistic_regression": LogisticRegression(**TRAIN_CONFIG.logistic_params),
        "random_forest": RandomForestClassifier(**TRAIN_CONFIG.rf_params),
    }
    if XGBOOST_AVAILABLE:
        models["xgboost"] = XGBClassifier(**TRAIN_CONFIG.xgb_params)
    return models


def _evaluate(model: object, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
    }


def train_and_register_best_model() -> Tuple[str, Dict[str, object]]:
    init_mlflow()
    X_train, X_test, y_train, y_test = preprocess_data()
    models = _build_models()

    best_model_name = ""
    best_score = -1.0
    best_model = None
    leaderboard: Dict[str, Dict[str, float]] = {}
    best_run_id = ""

    for model_name, model in models.items():
        with mlflow.start_run(run_name=model_name) as run:
            model.fit(X_train, y_train)
            metrics = _evaluate(model, X_test, y_test)
            log_run(model_name=model_name, params=model.get_params(), metrics=metrics)
            mlflow.sklearn.log_model(model, artifact_path="model")
            leaderboard[model_name] = metrics

            selection_metric = metrics[TRAIN_CONFIG.metrics_for_selection]
            if selection_metric > best_score:
                best_score = selection_metric
                best_model_name = model_name
                best_model = model
                best_run_id = run.info.run_id

            logger.info("Model=%s metrics=%s", model_name, metrics)

    if best_model is None:
        raise RuntimeError("No model was trained successfully.")

    PATHS.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, PATHS.best_model_path)
    with open(PATHS.models_dir / "leaderboard.json", "w", encoding="utf-8") as f:
        json.dump(leaderboard, f, indent=2)

    model_uri = f"runs:/{best_run_id}/model"
    register_model(model_uri=model_uri, run_id=best_run_id)

    summary = {
        "best_model": best_model_name,
        "best_metric": TRAIN_CONFIG.metrics_for_selection,
        "best_score": float(best_score),
        "best_model_path": str(PATHS.best_model_path),
        "mlflow_tracking_uri": mlflow.get_tracking_uri(),
        "leaderboard": leaderboard,
    }
    best_metrics = leaderboard.get(best_model_name, {})
    if best_metrics.get("roc_auc", 0.0) > 0.995 and best_metrics.get("pr_auc", 0.0) > 0.995:
        summary["quality_warning"] = (
            "Near-perfect ROC-AUC and PR-AUC detected. Dataset may be synthetic/easy; "
            "validate on tougher or real production data."
        )
    logger.info("Training summary: %s", summary)
    return best_model_name, summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    best, info = train_and_register_best_model()
    print(f"Best model: {best}")
    print(json.dumps(info, indent=2))
