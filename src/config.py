from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class Paths:
    project_root: Path = Path(__file__).resolve().parents[1]
    data_dir: Path = project_root / "data"
    models_dir: Path = project_root / "models"
    logs_dir: Path = project_root / "logs"
    raw_data_path: Path = data_dir / "creditcard.csv"
    processed_train_path: Path = data_dir / "train_processed.csv"
    processed_test_path: Path = data_dir / "test_processed.csv"
    feature_reference_path: Path = models_dir / "feature_reference.json"
    preprocessor_path: Path = models_dir / "preprocessor.joblib"
    input_schema_path: Path = models_dir / "input_schema.json"
    model_features_path: Path = models_dir / "model_features.json"
    best_model_path: Path = models_dir / "best_model.joblib"


@dataclass
class TrainConfig:
    test_size: float = 0.2
    random_state: int = 42
    target_col: str = "Class"
    smote_sampling_strategy: float = 0.2
    risk_threshold_high: float = 0.8
    risk_threshold_medium: float = 0.4
    metrics_for_selection: str = "roc_auc"
    logistic_params: Dict[str, object] = field(
        default_factory=lambda: {
            "max_iter": 1000,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "n_jobs": -1,
        }
    )
    rf_params: Dict[str, object] = field(
        default_factory=lambda: {
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_split": 4,
            "class_weight": "balanced_subsample",
            "random_state": 42,
            "n_jobs": -1,
        }
    )
    xgb_params: Dict[str, object] = field(
        default_factory=lambda: {
            "n_estimators": 350,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1,
        }
    )


@dataclass
class MlflowConfig:
    tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", f"file:{(Paths.project_root / 'mlruns').as_posix()}")
    experiment_name: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud_detection_experiments")
    registered_model_name: str = os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "fraud_detection_model")


@dataclass
class APIConfig:
    host: str = os.getenv("API_HOST", "0.0.0.0")
    port: int = int(os.getenv("API_PORT", "8000"))
    log_file: str = os.getenv("API_LOG_FILE", "logs/api_requests.log")


@dataclass
class MonitoringConfig:
    drift_threshold: float = float(os.getenv("DRIFT_THRESHOLD", "0.2"))
    psi_threshold: float = float(os.getenv("PSI_THRESHOLD", "0.25"))
    monitoring_log_path: str = os.getenv("MONITORING_LOG_FILE", "logs/monitoring.log")


PATHS = Paths()
TRAIN_CONFIG = TrainConfig()
MLFLOW_CONFIG = MlflowConfig()
API_CONFIG = APIConfig()
MONITORING_CONFIG = MonitoringConfig()

FEATURE_COLUMNS: List[str] = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
