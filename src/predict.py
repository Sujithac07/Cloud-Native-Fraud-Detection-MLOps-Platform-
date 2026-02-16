from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd

from src.config import PATHS, TRAIN_CONFIG

logger = logging.getLogger(__name__)


def load_model(model_path: str | Path | None = None) -> object:
    path = Path(model_path) if model_path else PATHS.best_model_path
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}.")
    return joblib.load(path)


def load_preprocessor() -> object:
    if not PATHS.preprocessor_path.exists():
        raise FileNotFoundError(f"Preprocessor not found at {PATHS.preprocessor_path}.")
    return joblib.load(PATHS.preprocessor_path)


def load_input_schema() -> Dict[str, object]:
    if not PATHS.input_schema_path.exists():
        raise FileNotFoundError(f"Input schema not found at {PATHS.input_schema_path}.")
    return json.loads(PATHS.input_schema_path.read_text(encoding="utf-8"))


def load_model_features() -> Dict[str, object]:
    if not PATHS.model_features_path.exists():
        raise FileNotFoundError(f"Model features file not found at {PATHS.model_features_path}.")
    return json.loads(PATHS.model_features_path.read_text(encoding="utf-8"))


def prepare_processed_features(transaction: Dict[str, object]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    schema = load_input_schema()
    raw_features = schema["raw_feature_names"]
    missing = [c for c in raw_features if c not in transaction]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    row = pd.DataFrame([{k: transaction[k] for k in raw_features}])
    preprocessor = load_preprocessor()
    transformed = preprocessor.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_meta = load_model_features()
    processed_feature_names = feature_meta["processed_feature_names"]
    processed_df = pd.DataFrame(transformed, columns=processed_feature_names)
    return row, processed_df


def get_risk_level(probability: float) -> str:
    if probability >= TRAIN_CONFIG.risk_threshold_high:
        return "HIGH"
    if probability >= TRAIN_CONFIG.risk_threshold_medium:
        return "MEDIUM"
    return "LOW"


def predict_transaction(transaction: Dict[str, float], model: object | None = None) -> Dict[str, object]:
    model_obj = model or load_model()
    _, processed_df = prepare_processed_features(transaction)
    prediction = int(model_obj.predict(processed_df)[0])
    probability = float(model_obj.predict_proba(processed_df)[0][1])
    return {
        "prediction": prediction,
        "fraud_probability": round(probability, 6),
        "risk_level": get_risk_level(probability),
        "processed_features": processed_df.iloc[0].to_dict(),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    schema = load_input_schema()
    sample = {col: 0.0 for col in schema["raw_feature_names"]}
    print(predict_transaction(sample))
