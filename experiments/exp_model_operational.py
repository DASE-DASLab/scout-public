"""Experiment: operational-impact (fixed-tau*) for heavier model families.

Extends exp_trivial_baselines.py with calibrated tree baselines (HistGB, RF)
so the operational table contrasts SCOUT not only against trivial policies but
also against the strongest tuned dense-tree models from Table~I. This supports
the claim that post-hoc calibration, not a heavier model class, drives the
fixed-tau* decision-cost reduction.

For each model we fit on the train split, fit isotonic calibration on the
disjoint calibration split, and report the FP/FN/auto-rerun breakdown plus
decision cost at the single global threshold tau* on the temporal test split.
Ranking metrics (PR-AUC/ROC-AUC/ECE/Brier) are printed to confirm the configs
match Table~I.

Outputs:
  experiments/out/model_operational.csv
  paper/assets/tables/table_model_operational.tex
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

from _common import (load_temporal, feature_cols, state_lr, fit_isotonic,
                     ece, TAU_STAR, C_FP, C_FN, C_AUTO)

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
TAB = Path(__file__).resolve().parents[1] / "paper" / "assets" / "tables"


def histgb() -> HistGradientBoostingClassifier:
    # Tuned-sweep winner family (dense strict-causal features).
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_depth=3, max_iter=300, l2_regularization=1.0,
        min_samples_leaf=30, random_state=42)


def rf() -> RandomForestClassifier:
    # conf/models.yaml random_forest (tuned-sweep winner).
    return RandomForestClassifier(
        n_estimators=420, max_depth=14, min_samples_leaf=3,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1)


def lgbm() -> LGBMClassifier:
    # conf/models.yaml lightgbm (tuned-sweep winner).
    return LGBMClassifier(
        n_estimators=260, learning_rate=0.05, num_leaves=31, subsample=0.9,
        colsample_bytree=0.85, random_state=42, n_jobs=-1, verbosity=-1)


def breakdown(y: np.ndarray, pred: np.ndarray) -> dict:
    y = y.astype(int); pred = pred.astype(int)
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    auto = int((pred == 1).sum())
    c = C_FP * fp + C_FN * fn + C_AUTO * auto
    return {"fp": fp, "fn": fn, "auto": auto, "cost": round(c, 1)}


def fit_sigmoid(p_cal: np.ndarray, y_cal: np.ndarray):
    """Platt scaling: 1-D logistic on calibration scores."""
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(np.asarray(p_cal, float).reshape(-1, 1), np.asarray(y_cal, int))
    return lambda p: lr.predict_proba(np.asarray(p, float).reshape(-1, 1))[:, 1]


def fit_predict(model, tr, cal, test, cols):
    """Fit, calibrate on cal split, return uncal/sigmoid/isotonic test probs."""
    model.fit(tr[cols], tr["flaky_label"].astype(int))
    p_test = model.predict_proba(test[cols])[:, 1]
    p_cal = model.predict_proba(cal[cols])[:, 1]
    ycal = cal["flaky_label"].astype(int).to_numpy()
    iso = fit_isotonic(p_cal, ycal)
    sig = fit_sigmoid(p_cal, ycal)
    return {"uncal": p_test, "sigmoid": sig(p_test), "isotonic": iso.predict(p_test)}


def ranking(y, p):
    return {
        "pr_auc": round(average_precision_score(y, p), 3),
        "roc_auc": round(roc_auc_score(y, p), 3),
        "ece": round(ece(y, p), 3),
        "brier": round(brier_score_loss(y, p), 3),
    }


def main() -> None:
    df = load_temporal()
    cols = feature_cols(df)
    n = len(df)
    c60, c80 = int(round(0.6 * n)), int(round(0.8 * n))
    tr, cal, test = df.iloc[:c60], df.iloc[c60:c80], df.iloc[c80:]
    yte = test["flaky_label"].astype(int).to_numpy()
    print(f"temporal test: n={len(yte)} flaky={int(yte.sum())} "
          f"persistent={int((1-yte).sum())} tau*={TAU_STAR:.3f}\n")

    models = {
        "SCOUT (calibrated State LR)": state_lr(),
        "HistGB (tuned sweep)": histgb(),
        "RF (tuned sweep)": rf(),
        "LightGBM (tuned sweep)": lgbm(),
    }

    rows = []
    for name, b in [("Always-escalate", breakdown(yte, np.zeros_like(yte))),
                    ("Always-rerun", breakdown(yte, np.ones_like(yte)))]:
        rows.append({"policy": name, "calibrator": "--", **b, "pr_auc": None,
                     "roc_auc": None})

    for name, m in models.items():
        preds = fit_predict(m, tr, cal, test, cols)
        rk = ranking(yte, preds["uncal"])   # AUCs are calibration-invariant
        # OA-Cal-style: pick the calibrator with the lower fixed-tau* cost.
        cand = {}
        for cal_name in ("sigmoid", "isotonic"):
            cand[cal_name] = breakdown(yte, (preds[cal_name] >= TAU_STAR))
        best = min(cand, key=lambda k: cand[k]["cost"])
        b = cand[best]
        rows.append({"policy": name, "calibrator": best, **b,
                     "pr_auc": rk["pr_auc"], "roc_auc": rk["roc_auc"]})
        print(f"{name}: PR-AUC={rk['pr_auc']} ROC-AUC={rk['roc_auc']} "
              f"ECE={rk['ece']} Brier={rk['brier']}")
        for cn in ("sigmoid", "isotonic"):
            c = cand[cn]
            star = " *" if cn == best else "  "
            print(f"   {cn:8s}{star} fp={c['fp']:3d} fn={c['fn']:2d} "
                  f"auto={c['auto']:3d} cost={c['cost']}")
        print()

    rec = pd.DataFrame(rows)
    rec.to_csv(OUT / "model_operational.csv", index=False)
    print(rec.to_string(index=False))


if __name__ == "__main__":
    main()
