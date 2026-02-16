from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, classification_report

from src.config import PATHS

logger = logging.getLogger(__name__)


def _plot_feature_importance(model: object, X_test: pd.DataFrame, output_dir: Path) -> None:
    if not hasattr(model, "feature_importances_"):
        return
    importances = model.feature_importances_
    order = importances.argsort()[::-1]
    plt.figure(figsize=(10, 5))
    plt.bar(range(len(importances)), importances[order])
    plt.xticks(range(len(importances)), [X_test.columns[i] for i in order], rotation=90)
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png")
    plt.close()


def _plot_shap_summary(model: object, X_test: pd.DataFrame, output_dir: Path) -> None:
    sample = X_test.sample(min(len(X_test), 1000), random_state=42)
    explainer = shap.Explainer(model, sample)
    shap_values = explainer(sample)
    shap.summary_plot(shap_values, sample, show=False)
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary.png")
    plt.close()


def evaluate_model() -> dict:
    if not PATHS.best_model_path.exists():
        raise FileNotFoundError(
            f"Best model not found at {PATHS.best_model_path}. Run training first."
        )
    if not PATHS.processed_test_path.exists():
        raise FileNotFoundError(
            f"Processed test data not found at {PATHS.processed_test_path}. Run preprocessing first."
        )

    model = joblib.load(PATHS.best_model_path)
    test_df = pd.read_csv(PATHS.processed_test_path)
    feature_meta = json.loads(PATHS.model_features_path.read_text(encoding="utf-8"))
    processed_feature_names = feature_meta["processed_feature_names"]
    target_col = feature_meta["target_col"]
    X_test = test_df[processed_feature_names]
    y_test = test_df[target_col]

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    output_dir = PATHS.models_dir / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.savefig(output_dir / "confusion_matrix.png")
    plt.close()

    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.savefig(output_dir / "roc_curve.png")
    plt.close()

    _plot_feature_importance(model, X_test, output_dir)
    _plot_shap_summary(model, X_test, output_dir)

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    with open(output_dir / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("Saved evaluation artifacts in %s", output_dir)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    print(json.dumps(evaluate_model(), indent=2))
