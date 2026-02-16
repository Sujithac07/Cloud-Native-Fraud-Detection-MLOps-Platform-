from __future__ import annotations

import json
import logging

from src.evaluate import evaluate_model
from src.predict import load_input_schema, predict_transaction
from src.train import train_and_register_best_model


def run_all() -> dict:
    best_model, train_summary = train_and_register_best_model()
    eval_summary = evaluate_model()
    schema = load_input_schema()
    sample = {}
    for col in schema["raw_feature_names"]:
        if col in schema["numeric_features"]:
            sample[col] = 100.0 if "amount" in col.lower() else 0.0
        elif col in schema["categorical_features"]:
            values = schema["categorical_values"].get(col, [])
            sample[col] = values[0] if values else ""
        else:
            sample[col] = ""
    prediction = predict_transaction(sample)
    return {
        "best_model": best_model,
        "train_summary": train_summary,
        "evaluation_keys": list(eval_summary.keys()),
        "sample_prediction": prediction,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    result = run_all()
    print(json.dumps(result, indent=2))
