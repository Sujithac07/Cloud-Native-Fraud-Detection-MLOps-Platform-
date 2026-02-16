from __future__ import annotations

import logging

import mlflow
from mlflow.tracking import MlflowClient

from src.config import MLFLOW_CONFIG

logger = logging.getLogger(__name__)


def register_model(model_uri: str, run_id: str) -> str:
    model_name = MLFLOW_CONFIG.registered_model_name
    try:
        registered = mlflow.register_model(model_uri=model_uri, name=model_name)
        client = MlflowClient()
        client.set_registered_model_alias(model_name, "production", registered.version)
        client.transition_model_version_stage(
            name=model_name,
            version=registered.version,
            stage="Production",
            archive_existing_versions=True,
        )
        client.set_model_version_tag(model_name, registered.version, "source_run_id", run_id)
        logger.info(
            "Registered model name=%s version=%s and moved to Production",
            model_name,
            registered.version,
        )
        return registered.version
    except Exception as exc:
        logger.warning("Model registry unavailable. Skipping registration. reason=%s", exc)
        return "local_only"
