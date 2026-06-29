from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)

from state_triage.interfaces.base import EvaluatorABC


@dataclass(slots=True)
class BinaryEvaluator(EvaluatorABC):
    fixed_fpr: float = 0.1

    def compute_metrics(self, y_true: pd.Series, y_pred: pd.Series, y_prob: pd.Series) -> dict[str, float]:
        y_t = y_true.astype(int).to_numpy()
        y_p = y_pred.astype(int).to_numpy()
        y_s = y_prob.astype(float).to_numpy()

        metrics: dict[str, float] = {
            "auc": float(roc_auc_score(y_t, y_s)) if len(np.unique(y_t)) > 1 else 0.5,
            "pr_auc": float(average_precision_score(y_t, y_s)),
            "f1": float(f1_score(y_t, y_p, zero_division=0)),
            "mcc": float(matthews_corrcoef(y_t, y_p)) if len(np.unique(y_p)) > 1 else 0.0,
            "recall_at_fixed_fpr": float(self._recall_at_fixed_fpr(y_t, y_s)),
        }
        return metrics

    def stat_test(self, result_a: pd.Series, result_b: pd.Series) -> dict[str, float]:
        a = result_a.to_numpy(dtype=float)
        b = result_b.to_numpy(dtype=float)
        if len(a) != len(b):
            raise ValueError("Paired test requires equal-length samples")

        try:
            stat, p_val = stats.wilcoxon(a, b, zero_method="zsplit", correction=True)
        except ValueError:
            stat, p_val = 0.0, 1.0

        effect = cliff_delta(a, b)
        ci_low, ci_high = bootstrap_ci(a - b)

        return {
            "statistic": float(stat),
            "p_value": float(p_val),
            "effect_size": float(effect),
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
        }

    def _recall_at_fixed_fpr(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        valid = np.where(fpr <= self.fixed_fpr)[0]
        if valid.size == 0:
            return 0.0
        return float(tpr[valid[-1]])



def cliff_delta(a: np.ndarray, b: np.ndarray) -> float:
    more = 0
    less = 0
    for ai in a:
        more += int(np.sum(ai > b))
        less += int(np.sum(ai < b))
    n = len(a) * len(b)
    if n == 0:
        return 0.0
    return float((more - less) / n)



def bootstrap_ci(values: np.ndarray, n_bootstrap: int = 2000, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(n_bootstrap):
        sample = rng.choice(values, size=len(values), replace=True)
        boot.append(float(np.mean(sample)))
    return float(np.percentile(boot, 100 * alpha / 2)), float(np.percentile(boot, 100 * (1 - alpha / 2)))
