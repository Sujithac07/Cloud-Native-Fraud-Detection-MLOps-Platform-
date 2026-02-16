from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import requests
import shap
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.config import PATHS
from src.predict import (
    load_input_schema,
    load_model,
    load_model_features,
    predict_transaction,
    prepare_processed_features,
)
from src.train import train_and_register_best_model

BATCH_API_LIMIT = 1000


def _default_inputs(schema_dict: Dict[str, object]) -> Dict[str, object]:
    defaults: Dict[str, object] = {}
    for feat in schema_dict["raw_feature_names"]:
        if feat in schema_dict["numeric_features"]:
            defaults[feat] = 100.0 if "amount" in feat.lower() else 0.0
        elif feat in schema_dict["categorical_features"]:
            opts = schema_dict["categorical_values"].get(feat, [])
            defaults[feat] = opts[0] if opts else ""
        else:
            defaults[feat] = ""
    return defaults


def _load_training_dataframe() -> pd.DataFrame | None:
    if not PATHS.raw_data_path.exists():
        return None
    try:
        return pd.read_csv(PATHS.raw_data_path)
    except Exception:
        return None


def _sample_input(df: pd.DataFrame, schema_dict: Dict[str, object], fraud_only: bool | None) -> Dict[str, object]:
    target_col = schema_dict.get("target_col", "is_fraud")
    sampled = df.copy()
    if fraud_only is True and target_col in sampled.columns:
        sampled = sampled[sampled[target_col] == 1]
    if fraud_only is False and target_col in sampled.columns:
        sampled = sampled[sampled[target_col] == 0]
    if sampled.empty:
        sampled = df
    row = sampled.sample(1).iloc[0].to_dict()
    return {k: row.get(k, "") for k in schema_dict["raw_feature_names"]}


def _safe_get_json(url: str, timeout: int = 8) -> Dict[str, object] | None:
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None
    return None


st.set_page_config(page_title="Fraud MLOps Control Plane", layout="wide")
st.title("Fraud MLOps Control Plane")

default_api_url = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
api_url = st.sidebar.text_input("API URL", value=default_api_url)

st.sidebar.subheader("Dataset")
st.sidebar.write(f"Path: `{PATHS.raw_data_path}`")
if PATHS.raw_data_path.exists():
    st.sidebar.success("Dataset is persisted locally.")
else:
    st.sidebar.warning("Dataset missing. Upload once to persist it.")

uploaded = st.sidebar.file_uploader("Upload CSV (one-time)", type=["csv"])
if uploaded is not None:
    PATHS.data_dir.mkdir(parents=True, exist_ok=True)
    PATHS.raw_data_path.write_bytes(uploaded.getvalue())
    st.sidebar.success("Dataset saved.")

if st.sidebar.button("Retrain On Current Dataset"):
    with st.spinner("Training model..."):
        train_and_register_best_model()
    st.sidebar.success("Training complete.")
    st.rerun()

if not PATHS.best_model_path.exists():
    st.warning("No model found. Training one now.")
    train_and_register_best_model()

model = load_model()
schema = load_input_schema()
feature_meta = load_model_features()
raw_features = schema["raw_feature_names"]
numeric_features = set(schema["numeric_features"])
categorical_features = schema["categorical_features"]
categorical_values = schema["categorical_values"]
train_df = _load_training_dataframe()

if "txn_inputs" not in st.session_state:
    st.session_state["txn_inputs"] = _default_inputs(schema)

tab_single, tab_batch, tab_monitor, tab_model = st.tabs(
    ["Single Prediction", "Batch Prediction", "Monitoring", "Model & Registry"]
)

with tab_single:
    quick1, quick2, quick3 = st.columns(3)
    if quick1.button("Auto-fill Random"):
        if train_df is not None:
            st.session_state["txn_inputs"] = _sample_input(train_df, schema, fraud_only=None)
            st.rerun()
    if quick2.button("Auto-fill Legitimate"):
        if train_df is not None:
            st.session_state["txn_inputs"] = _sample_input(train_df, schema, fraud_only=False)
            st.rerun()
    if quick3.button("Auto-fill Fraud"):
        if train_df is not None:
            st.session_state["txn_inputs"] = _sample_input(train_df, schema, fraud_only=True)
            st.rerun()

    st.subheader("Transaction Input")
    inputs: Dict[str, object] = {}
    col1, col2, col3 = st.columns(3)
    cols = [col1, col2, col3]
    for idx, feature in enumerate(raw_features):
        with cols[idx % 3]:
            if feature in numeric_features:
                value = float(st.session_state["txn_inputs"].get(feature, 0.0))
                inputs[feature] = st.number_input(feature, value=value, key=f"num_{feature}")
            elif feature in categorical_features:
                options = categorical_values.get(feature, [])
                current = st.session_state["txn_inputs"].get(feature, options[0] if options else "")
                if options:
                    index = options.index(current) if current in options else 0
                    inputs[feature] = st.selectbox(feature, options=options, index=index, key=f"cat_{feature}")
                else:
                    inputs[feature] = st.text_input(feature, value=str(current), key=f"txt_{feature}")
            else:
                current = st.session_state["txn_inputs"].get(feature, "")
                inputs[feature] = st.text_input(feature, value=str(current), key=f"txt_{feature}")
    st.session_state["txn_inputs"] = inputs

    if st.button("Predict Fraud Risk"):
        try:
            response = requests.post(f"{api_url}/predict", json=inputs, timeout=12)
            if response.status_code == 200:
                result = response.json()
            elif response.status_code == 422:
                st.error(f"Invalid input: {response.text}")
                result = None
            else:
                st.warning("API unavailable, using local fallback.")
                result = predict_transaction(inputs, model=model)

            if result:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Prediction", "Fraud" if result["prediction"] == 1 else "Legitimate")
                c2.metric("Fraud Probability", f"{result['fraud_probability']:.4f}")
                c3.metric("Risk Level", result["risk_level"])
                c4.metric("Drift Ratio", f"{result.get('drift_ratio', 0):.4f}")

                st.subheader("SHAP Explanation")
                _, processed_df = prepare_processed_features(inputs)
                processed_df = processed_df[feature_meta["processed_feature_names"]]
                try:
                    explainer = shap.Explainer(model, processed_df)
                    shap_values = explainer(processed_df)

                    # Safe plotting path: draw a bounded-size bar chart with readable labels.
                    values = shap_values.values[0]
                    names = list(processed_df.columns)
                    top_k = 12
                    order = sorted(range(len(values)), key=lambda i: abs(values[i]), reverse=True)[:top_k]
                    chart_df = pd.DataFrame(
                        {
                            "feature": [names[i] for i in order],
                            "shap_value": [float(values[i]) for i in order],
                        }
                    ).sort_values("shap_value")
                    chart_df["abs_value"] = chart_df["shap_value"].abs()

                    max_abs = float(chart_df["abs_value"].max()) if not chart_df.empty else 0.0
                    if max_abs < 1e-8:
                        st.info(
                            "SHAP impacts are near zero for this transaction. "
                            "Try Auto-fill Fraud/Random to see stronger feature effects."
                        )
                        st.dataframe(chart_df[["feature", "shap_value"]], use_container_width=True)
                    else:
                        fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
                        colors = ["#d9534f" if v > 0 else "#5bc0de" for v in chart_df["shap_value"]]
                        bars = ax.barh(chart_df["feature"], chart_df["shap_value"], color=colors)
                        ax.set_title("Top SHAP Feature Contributions")
                        ax.set_xlabel("SHAP value impact")
                        ax.set_ylabel("Feature")
                        x_pad = max_abs * 0.15
                        ax.set_xlim(-max_abs - x_pad, max_abs + x_pad)

                        for bar, val in zip(bars, chart_df["shap_value"]):
                            y = bar.get_y() + bar.get_height() / 2
                            txt = f"{val:+.6f}"
                            if val >= 0:
                                ax.text(val + x_pad * 0.05, y, txt, va="center", ha="left", fontsize=9)
                            else:
                                ax.text(val - x_pad * 0.05, y, txt, va="center", ha="right", fontsize=9)

                        plt.tight_layout()
                        st.pyplot(fig)
                        st.caption("Positive SHAP pushes toward fraud, negative pushes toward legitimate.")
                        st.dataframe(
                            chart_df[["feature", "shap_value"]].sort_values(
                                "shap_value", key=lambda s: s.abs(), ascending=False
                            ),
                            use_container_width=True,
                        )
                except Exception as shap_exc:
                    st.warning(f"SHAP visualization fallback used: {shap_exc}")
                    st.json(result)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

with tab_batch:
    st.subheader("Batch Scoring")
    st.write("Upload a CSV with the same input feature columns to score multiple transactions.")
    st.caption(f"Large files are automatically chunked in batches of {BATCH_API_LIMIT}.")
    batch_file = st.file_uploader("Batch CSV", type=["csv"], key="batch_csv")
    if batch_file is not None:
        batch_df = pd.read_csv(batch_file)
        st.write(f"Rows: {len(batch_df)}")
        st.dataframe(batch_df.head(10), use_container_width=True)
        if st.button("Run Batch Prediction"):
            try:
                payload = batch_df.to_dict(orient="records")
                all_predictions = []
                total = len(payload)
                chunks = max((total + BATCH_API_LIMIT - 1) // BATCH_API_LIMIT, 1)
                progress = st.progress(0.0)

                for idx in range(chunks):
                    start = idx * BATCH_API_LIMIT
                    end = min(start + BATCH_API_LIMIT, total)
                    chunk_payload = payload[start:end]
                    r = requests.post(f"{api_url}/predict/batch", json=chunk_payload, timeout=120)
                    if r.status_code != 200:
                        st.error(f"Batch scoring failed on chunk {idx + 1}/{chunks}: {r.status_code} {r.text}")
                        break
                    out = r.json()
                    all_predictions.extend(out.get("predictions", []))
                    progress.progress((idx + 1) / chunks)

                if len(all_predictions) == total:
                    pred_df = pd.DataFrame(all_predictions)
                    summary = {
                        "count": int(total),
                        "fraud_predicted": int(pred_df["prediction"].sum()) if not pred_df.empty else 0,
                        "high_risk_count": int((pred_df["risk_level"] == "HIGH").sum()) if not pred_df.empty else 0,
                        "avg_probability": float(pred_df["fraud_probability"].mean()) if not pred_df.empty else 0.0,
                    }
                    st.success("Batch prediction complete.")
                    st.json(summary)
                    st.dataframe(pred_df.head(200), use_container_width=True)
            except Exception as exc:
                st.error(f"Batch request failed: {exc}")

with tab_monitor:
    st.subheader("Live Monitoring")
    live = _safe_get_json(f"{api_url}/metrics/live")
    if live:
        c1, c2, c3 = st.columns(3)
        c1.metric("Window Size", str(live["window_size"]))
        c2.metric("Mean Probability", f"{live['mean_probability']:.4f}")
        c3.metric("P95 Probability", f"{live['p95_probability']:.4f}")

        recent = live.get("recent_predictions", [])
        if recent:
            recent_df = pd.DataFrame(recent)
            st.line_chart(recent_df["probability"], height=220)
            st.dataframe(recent_df.tail(30), use_container_width=True)
    else:
        st.info("Live metrics unavailable. Ensure API is running.")

    st.subheader("Monitoring Logs")
    monitoring_log_path = PATHS.logs_dir / "monitoring.log"
    if monitoring_log_path.exists():
        lines = monitoring_log_path.read_text(encoding="utf-8").splitlines()[-40:]
        st.code("\n".join(lines), language="text")
    else:
        st.info("No monitoring logs available yet.")

with tab_model:
    st.subheader("Model Diagnostics")
    model_info = _safe_get_json(f"{api_url}/model/info")
    if model_info:
        st.write(f"Model path: `{model_info['model_path']}`")
        leaderboard = model_info.get("leaderboard")
        if leaderboard:
            st.dataframe(pd.DataFrame(leaderboard).T, use_container_width=True)
    else:
        st.info("Model metadata unavailable from API.")

    eval_dir = PATHS.models_dir / "evaluation"
    report_path = eval_dir / "classification_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        st.subheader("Classification Report")
        st.dataframe(pd.DataFrame(report).T, use_container_width=True)
