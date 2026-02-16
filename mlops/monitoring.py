from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import MONITORING_CONFIG, PATHS

logger = logging.getLogger(__name__)


def setup_monitoring_logger() -> logging.Logger:
    Path(PATHS.logs_dir).mkdir(parents=True, exist_ok=True)
    logger_ = logging.getLogger("monitoring")
    logger_.setLevel(logging.INFO)
    if not logger_.handlers:
        fh = logging.FileHandler(MONITORING_CONFIG.monitoring_log_path)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fh.setFormatter(fmt)
        logger_.addHandler(fh)
    return logger_


def log_prediction_distribution(probabilities: Iterable[float]) -> Dict[str, float]:
    probs = np.array(list(probabilities), dtype=float)
    stats = {
        "count": float(len(probs)),
        "mean_probability": float(np.mean(probs)) if len(probs) else 0.0,
        "high_risk_ratio": float(np.mean(probs >= 0.8)) if len(probs) else 0.0,
    }
    mon_logger = setup_monitoring_logger()
    mon_logger.info("prediction_distribution=%s", stats)
    return stats


def _load_reference_stats() -> Dict[str, Dict[str, float]]:
    if not PATHS.feature_reference_path.exists():
        raise FileNotFoundError(
            f"Feature reference stats not found at {PATHS.feature_reference_path}. Run preprocessing first."
        )
    with open(PATHS.feature_reference_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    if len(reference) == 0 or len(current) == 0:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    breakpoints = np.percentile(reference, quantiles)
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 3:
        return 0.0
    ref_hist, _ = np.histogram(reference, bins=breakpoints)
    cur_hist, _ = np.histogram(current, bins=breakpoints)
    ref_perc = np.clip(ref_hist / max(ref_hist.sum(), 1), 1e-6, None)
    cur_perc = np.clip(cur_hist / max(cur_hist.sum(), 1), 1e-6, None)
    psi = np.sum((cur_perc - ref_perc) * np.log(cur_perc / ref_perc))
    return float(psi)


def detect_data_drift(new_data: pd.DataFrame, alpha: float = 0.05) -> Dict[str, object]:
    reference = _load_reference_stats()
    means = reference["means"]
    stds = reference["stds"]
    drifted_features: List[str] = []
    report: Dict[str, Dict[str, float]] = {}

    reference_cols = list(means.keys())
    for col in reference_cols:
        if col not in new_data.columns:
            continue
        col_data = new_data[col].astype(float).dropna()
        if col_data.empty:
            continue
        ref_mean = means.get(col, 0.0)
        ref_std = stds.get(col, 1.0) or 1e-6
        synthetic_ref = np.random.normal(ref_mean, ref_std, size=max(len(col_data), 2000))
        ks_stat, pvalue = ks_2samp(col_data.values, synthetic_ref)
        psi = _compute_psi(synthetic_ref, col_data.values)
        is_drifted = bool(
            ((pvalue < alpha) and (ks_stat >= MONITORING_CONFIG.drift_threshold))
            or (psi >= MONITORING_CONFIG.psi_threshold)
        )
        report[col] = {
            "ks_stat": float(ks_stat),
            "pvalue": float(pvalue),
            "psi": float(psi),
            "drifted": bool(is_drifted),
        }
        if is_drifted:
            drifted_features.append(col)

    psi_values = [v["psi"] for v in report.values()] if report else []
    result = {
        "drifted_features": drifted_features,
        "drift_ratio": (len(drifted_features) / len(reference_cols)) if reference_cols else 0.0,
        "psi_mean": float(np.mean(psi_values)) if psi_values else 0.0,
        "psi_max": float(np.max(psi_values)) if psi_values else 0.0,
        "report": report,
        "alert": (len(drifted_features) / len(reference_cols)) >= MONITORING_CONFIG.drift_threshold
        if reference_cols
        else False,
    }
    mon_logger = setup_monitoring_logger()
    mon_logger.info("drift_result=%s", result)
    return result
