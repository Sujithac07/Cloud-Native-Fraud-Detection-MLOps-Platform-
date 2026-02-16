from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

from src.config import PATHS, TRAIN_CONFIG
from src.data_ingestion import load_creditcard_data

logger = logging.getLogger(__name__)


def _detect_target_col(df: pd.DataFrame) -> str:
    candidates = [TRAIN_CONFIG.target_col, "is_fraud", "target", "fraud"]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"Unable to find target column. Expected one of: {candidates}")


def _detect_id_like_columns(X: pd.DataFrame) -> list[str]:
    drop_cols: list[str] = []
    for col in X.columns:
        lower = col.lower()
        series = X[col]
        if lower == "id" or lower.endswith("_id"):
            drop_cols.append(col)
            continue
        if pd.api.types.is_numeric_dtype(series):
            unique_ratio = series.nunique(dropna=True) / max(len(series), 1)
            # Near-unique monotonic numeric columns are typically record identifiers.
            if unique_ratio > 0.995 and (series.is_monotonic_increasing or series.is_monotonic_decreasing):
                drop_cols.append(col)
    return sorted(set(drop_cols))


def preprocess_data(
    csv_path: str | Path | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = load_creditcard_data(csv_path)
    target_col = _detect_target_col(df)
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].astype(int).copy()
    dropped_features = _detect_id_like_columns(X)
    if dropped_features:
        logger.warning("Dropping ID-like columns from training/inference: %s", dropped_features)
        X = X.drop(columns=dropped_features)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TRAIN_CONFIG.test_size,
        random_state=TRAIN_CONFIG.random_state,
        stratify=y,
    )

    numeric_cols = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ],
        remainder="drop",
    )
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()

    if sparse.issparse(X_train_processed):
        X_train_processed = X_train_processed.toarray()
    if sparse.issparse(X_test_processed):
        X_test_processed = X_test_processed.toarray()

    X_train_processed_df = pd.DataFrame(X_train_processed, columns=feature_names)
    X_test_processed_df = pd.DataFrame(X_test_processed, columns=feature_names)

    smote = SMOTE(
        sampling_strategy=TRAIN_CONFIG.smote_sampling_strategy,
        random_state=TRAIN_CONFIG.random_state,
    )
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_processed_df, y_train)

    train_df = X_train_resampled.copy()
    train_df[target_col] = y_train_resampled

    test_df = X_test_processed_df.reset_index(drop=True).copy()
    test_df[target_col] = y_test.reset_index(drop=True).to_numpy()

    PATHS.data_dir.mkdir(parents=True, exist_ok=True)
    PATHS.models_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(PATHS.processed_train_path, index=False)
    test_df.to_csv(PATHS.processed_test_path, index=False)

    feature_reference = {
        "means": X_train_processed_df.mean().to_dict(),
        "stds": X_train_processed_df.std().replace(0, 1e-6).to_dict(),
    }
    with open(PATHS.feature_reference_path, "w", encoding="utf-8") as f:
        json.dump(feature_reference, f, indent=2)
    with open(PATHS.model_features_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "processed_feature_names": feature_names,
                "target_col": target_col,
                "dropped_features": dropped_features,
            },
            f,
            indent=2,
        )
    with open(PATHS.input_schema_path, "w", encoding="utf-8") as f:
        schema = {
            "raw_feature_names": X.columns.tolist(),
            "numeric_features": numeric_cols,
            "categorical_features": categorical_cols,
            "categorical_values": {
                c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in categorical_cols
            },
            "target_col": target_col,
            "dropped_features": dropped_features,
        }
        json.dump(schema, f, indent=2)
    joblib.dump(preprocessor, PATHS.preprocessor_path)

    logger.info("Saved processed train data to %s", PATHS.processed_train_path)
    logger.info("Saved processed test data to %s", PATHS.processed_test_path)
    logger.info("Saved feature reference to %s", PATHS.feature_reference_path)
    logger.info("Saved preprocessor to %s", PATHS.preprocessor_path)
    logger.info("Saved input schema to %s", PATHS.input_schema_path)

    return (
        X_train_resampled,
        X_test_processed_df.reset_index(drop=True),
        y_train_resampled,
        y_test.reset_index(drop=True),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    preprocess_data()
