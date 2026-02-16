from __future__ import annotations

import logging
from typing import Dict

import mlflow

from src.config import MLFLOW_CONFIG

logger = logging.getLogger(__name__)


def init_mlflow() -> None:
    tracking_uri = MLFLOW_CONFIG.tracking_uri
    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(MLFLOW_CONFIG.experiment_name)
    except Exception:
        fallback_uri = "file:./mlruns"
        mlflow.set_tracking_uri(fallback_uri)
        mlflow.set_experiment(MLFLOW_CONFIG.experiment_name)
        tracking_uri = fallback_uri
        logger.warning("MLflow remote URI unreachable. Falling back to local file store: %s", fallback_uri)
    logger.info(
        "Initialized MLflow: tracking_uri=%s experiment=%s",
        tracking_uri,
        MLFLOW_CONFIG.experiment_name,
    )


def log_run(model_name: str, params: Dict[str, object], metrics: Dict[str, float]) -> None:
    mlflow.log_param("model_name", model_name)
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
