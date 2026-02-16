from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification

from src.config import PATHS

logger = logging.getLogger(__name__)


def load_creditcard_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    path = Path(csv_path) if csv_path else PATHS.raw_data_path
    if not path.exists():
        logger.warning("Dataset not found at %s. Generating synthetic fallback dataset.", path)
        return generate_synthetic_creditcard_data(save_path=path)
    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path)
    logger.info("Loaded dataset with shape=%s", df.shape)
    return df


def generate_synthetic_creditcard_data(
    n_samples: int = 20000, fraud_ratio: float = 0.02, save_path: str | Path | None = None
) -> pd.DataFrame:
    X, y = make_classification(
        n_samples=n_samples,
        n_features=30,
        n_informative=12,
        n_redundant=10,
        n_clusters_per_class=2,
        weights=[1.0 - fraud_ratio, fraud_ratio],
        class_sep=1.2,
        random_state=42,
    )
    cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    df = pd.DataFrame(X, columns=cols)
    df["Amount"] = (df["Amount"].abs() * 100).round(2)
    df["Time"] = (df["Time"].abs() * 1000).round(0)
    df["Class"] = y.astype(int)

    path = Path(save_path) if save_path else PATHS.raw_data_path
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved synthetic dataset to %s with shape=%s", path, df.shape)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    dataset = load_creditcard_data()
    print(dataset.head())
