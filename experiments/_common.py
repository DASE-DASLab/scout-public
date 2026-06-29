"""Shared helpers for ICSE revision experiments.

Reuses the project's calibration/cost modules so new experiments match the
paper's methodology exactly (same tau*, same decision-cost definition, same
State LR config).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression

from state_triage.calibration.selection import analytic_tau_star, decision_cost_at_tau

ART = Path(__file__).resolve().parents[1] / "artifacts"

# Default cost model from the paper: (c_fp, c_fn, c_auto) = (1, 8, 0.15) -> tau* ~ 0.128
C_FP, C_FN, C_AUTO = 1.0, 8.0, 0.15
TAU_STAR = analytic_tau_star(c_fp=C_FP, c_fn=C_FN, c_auto=C_AUTO)


def state_lr() -> object:
    """State LR exactly as in models/backends.py."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.8, max_iter=1200, solver="lbfgs",
                           class_weight="balanced", random_state=42),
    )


def load_temporal() -> pd.DataFrame:
    """Load the synthetic main benchmark, joined with run start times and sorted
    in temporal order (earliest first)."""
    feats = pd.read_parquet(ART / "features.parquet")
    runs = pd.read_parquet(ART / "runs.parquet")[["run_id", "start_time_utc"]]
    df = feats.merge(runs, on="run_id", how="inner")
    df = df.sort_values("start_time_utc").reset_index(drop=True)
    return df


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("f_")]


def ece(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error with equal-width bins (matches paper)."""
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    total = len(p)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        conf = p[m].mean()
        acc = y_true[m].mean()
        e += (m.sum() / total) * abs(acc - conf)
    return float(e)


def cost(y_true: np.ndarray, p: np.ndarray, tau: float = TAU_STAR,
         sample_weight: np.ndarray | None = None) -> float:
    return decision_cost_at_tau(
        np.asarray(y_true), np.asarray(p), tau,
        c_fp=C_FP, c_fn=C_FN, c_auto=C_AUTO, sample_weight=sample_weight,
    )


def fit_isotonic(p_cal: np.ndarray, y_cal: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(np.asarray(p_cal, dtype=float), np.asarray(y_cal, dtype=float))
    return iso
