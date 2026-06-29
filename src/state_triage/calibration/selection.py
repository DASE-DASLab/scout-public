from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from state_triage.calibration.calibrators import CalibratorABC


def analytic_tau_star(*, c_fp: float, c_fn: float, c_auto: float) -> float:
    denom = float(c_fp + c_fn)
    return 0.5 if denom <= 0 else float((c_auto + c_fp) / denom)


def decision_cost_at_tau(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tau: float,
    *,
    c_fp: float,
    c_fn: float,
    c_auto: float,
    sample_weight: np.ndarray | None = None,
) -> float:
    y = y_true.astype(int)
    p = y_prob.astype(float)
    pred = (p >= float(tau)).astype(int)
    fp = ((pred == 1) & (y == 0)).astype(float)
    fn = ((pred == 0) & (y == 1)).astype(float)
    auto = (pred == 1).astype(float)
    if sample_weight is not None:
        w = sample_weight.astype(float)
        fp = fp * w
        fn = fn * w
        auto = auto * w
    return float(c_fp * float(fp.sum()) + c_fn * float(fn.sum()) + c_auto * float(auto.sum()))


@dataclass(frozen=True, slots=True)
class CrossfitUcb:
    mean: float
    std: float
    ucb: float


def crossfit_ucb_cost(
    calibrator: CalibratorABC,
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    tau: float,
    *,
    c_fp: float,
    c_fn: float,
    c_auto: float,
    sample_weight: np.ndarray | None = None,
    kappa: float = 1.0,
    repeats: int = 30,
    seed: int = 42,
) -> CrossfitUcb:
    rng = np.random.default_rng(int(seed))
    n = int(len(y_cal))
    if n < 10:
        return CrossfitUcb(mean=float("nan"), std=float("nan"), ucb=float("nan"))

    vals: list[float] = []
    for _ in range(int(repeats)):
        idx = rng.permutation(n)
        mid = max(1, n // 2)
        fit_idx = idx[:mid]
        te_idx = idx[mid:]
        if len(te_idx) <= 0:
            continue
        # Guard: some calibrators (notably LR-based) require both classes in the
        # fit split. With highly imbalanced/low-n calibration windows, a random
        # half split can be single-class; skip such repeats.
        if len(np.unique(y_cal[fit_idx].astype(int))) < 2:
            continue
        sw_fit = None if sample_weight is None else sample_weight[fit_idx]
        sw_te = None if sample_weight is None else sample_weight[te_idx]
        try:
            model = calibrator.fit(p_cal[fit_idx], y_cal[fit_idx], sample_weight=sw_fit)
            p_hat = calibrator.apply(model, p_cal[te_idx])
        except Exception:  # noqa: BLE001 - robustness to small-n edge cases
            continue
        vals.append(
            decision_cost_at_tau(
                y_cal[te_idx],
                p_hat,
                tau,
                c_fp=float(c_fp),
                c_fn=float(c_fn),
                c_auto=float(c_auto),
                sample_weight=sw_te,
            )
        )

    if not vals:
        return CrossfitUcb(mean=float("nan"), std=float("nan"), ucb=float("nan"))
    arr = np.asarray(vals, dtype=float)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    kk = float(kappa)
    if not np.isfinite(kk) or kk < 0:
        kk = 1.0
    return CrossfitUcb(mean=mu, std=sd, ucb=float(mu + kk * sd))


def select_calibrator_by_cost_ucb(
    calibrators: list[CalibratorABC],
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    tau: float,
    *,
    c_fp: float,
    c_fn: float,
    c_auto: float,
    sample_weight: np.ndarray | None = None,
    small_n: int = 250,
    smooth_names: set[str] | None = None,
    kappa: float = 1.0,
    repeats: int = 30,
    seed: int = 42,
) -> tuple[CalibratorABC, dict[str, Any]]:
    if not calibrators:
        raise ValueError("calibrators must be non-empty")
    n = int(len(y_cal))
    # In small calibration sets, high-variance calibrators (especially isotonic) can overfit.
    # We therefore default to a low-variance candidate set; callers can override via `smooth_names`.
    smooth = smooth_names or {"sigmoid", "beta", "calib_tree"}
    cands = calibrators
    if n < int(small_n):
        cands = [c for c in calibrators if c.name in smooth] or calibrators

    diag: dict[str, Any] = {
        "n_cal": n,
        "repeats": int(repeats),
        "small_n": int(small_n),
        "kappa": float(kappa),
        "candidates": [c.name for c in cands],
        "scores": {},
    }
    best = None
    best_score = float("inf")
    for c in cands:
        s = crossfit_ucb_cost(
            c,
            p_cal,
            y_cal,
            tau,
            c_fp=float(c_fp),
            c_fn=float(c_fn),
            c_auto=float(c_auto),
            sample_weight=sample_weight,
            kappa=float(kappa),
            repeats=int(repeats),
            seed=int(seed),
        )
        diag["scores"][c.name] = {"mean": float(s.mean), "std": float(s.std), "ucb": float(s.ucb)}
        if np.isnan(s.ucb):
            continue
        if float(s.ucb) < best_score:
            best_score = float(s.ucb)
            best = c
    if best is None:
        best = cands[0]
        diag["fallback"] = "all_ucb_nan"
    diag["chosen"] = best.name
    return best, diag


def importance_weights_logistic(
    x_src_cal: np.ndarray,
    x_tgt: np.ndarray,
    *,
    clip_low: float = 0.05,
    clip_high: float = 20.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    x_src = x_src_cal.astype(float)
    x_tgt2 = x_tgt.astype(float)
    x = np.vstack([x_src, x_tgt2])
    y = np.concatenate([np.zeros(len(x_src)), np.ones(len(x_tgt2))])
    dom = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, random_state=int(seed)))
    dom.fit(x, y)
    p = dom.predict_proba(x_src)[:, 1].astype(float)
    # p(target|x) / p(source|x) * n_src/n_tgt
    ratio = (p / np.clip(1.0 - p, 1e-6, None)) * (len(x_src) / max(1, len(x_tgt2)))
    w = np.clip(ratio.astype(float), float(clip_low), float(clip_high))

    try:
        auc = float(roc_auc_score(y, dom.predict_proba(x)[:, 1]))
    except Exception:  # noqa: BLE001 - diagnostics only
        auc = float("nan")
    ess = float((np.sum(w) ** 2) / max(1e-12, float(np.sum(w * w))))
    stats = {
        "domain_auc": auc,
        "w_p95": float(np.percentile(w, 95)) if len(w) else float("nan"),
        "w_median": float(np.median(w)) if len(w) else float("nan"),
        "ess": ess,
        "n_cal": float(len(x_src)),
        "clip_low": float(clip_low),
        "clip_high": float(clip_high),
    }
    return w, stats


def should_disable_weighting(
    stats: dict[str, float],
    *,
    auc_gate: float = 0.8,
    ess_frac: float = 0.5,
) -> bool:
    auc = float(stats.get("domain_auc", float("nan")))
    w_p95 = float(stats.get("w_p95", float("nan")))
    w_med = float(stats.get("w_median", float("nan")))
    ess = float(stats.get("ess", float("nan")))
    n_cal = float(stats.get("n_cal", float("nan")))
    if not np.isfinite(auc) or not np.isfinite(ess) or not np.isfinite(n_cal):
        return True
    if ess <= float(ess_frac) * n_cal:
        return True
    # If the domain classifier is highly separable and weights saturate at clip bounds,
    # the IW estimate tends to be high-variance and unstable.
    if auc >= float(auc_gate) and (w_p95 <= float(stats.get("clip_low", 0.05)) + 1e-12 or w_med >= float(stats.get("clip_high", 20.0)) - 1e-12):
        return True
    return False
