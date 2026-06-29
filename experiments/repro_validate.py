"""Validate that our standalone experiment harness reproduces SCOUT.pdf headline
numbers before we build new experiments on top of it.

Targets:
  - State LR temporal-split PR-AUC ~ 0.199
  - temporal 60/20/20: uncalibrated cost ~ 765.4 (== always-rerun), isotonic ~ 496.9
  - always-escalate cost ~ 648.0
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from _common import (load_temporal, feature_cols, state_lr, fit_isotonic,
                     cost, TAU_STAR, C_FP, C_FN, C_AUTO)


def main() -> None:
    df = load_temporal()
    cols = feature_cols(df)
    n = len(df)
    y = df["flaky_label"].astype(int).to_numpy()
    print(f"n={n}  flaky_rate={y.mean():.4f}  tau*={TAU_STAR:.4f}  cols={len(cols)}")

    # --- temporal 80/20 PR-AUC ---
    cut = int(round(0.8 * n))
    tr, te = df.iloc[:cut], df.iloc[cut:]
    m = state_lr()
    m.fit(tr[cols], tr["flaky_label"].astype(int))
    p_te = m.predict_proba(te[cols])[:, 1]
    pr = average_precision_score(te["flaky_label"].astype(int), p_te)
    print(f"[80/20] State LR PR-AUC = {pr:.4f}  (paper 0.199)")

    # --- temporal 60/20/20 decision cost at fixed tau* ---
    c60, c80 = int(round(0.6 * n)), int(round(0.8 * n))
    tr = df.iloc[:c60]
    cal = df.iloc[c60:c80]
    test = df.iloc[c80:]
    yte = test["flaky_label"].astype(int).to_numpy()
    print(f"[60/20/20] sizes train={len(tr)} cal={len(cal)} test={len(test)} "
          f"test_flaky={int(yte.sum())}")

    m = state_lr()
    m.fit(tr[cols], tr["flaky_label"].astype(int))
    p_cal = m.predict_proba(cal[cols])[:, 1]
    p_test = m.predict_proba(test[cols])[:, 1]

    iso = fit_isotonic(p_cal, cal["flaky_label"].astype(int).to_numpy())
    p_test_iso = iso.predict(p_test)

    c_unc = cost(yte, p_test)
    c_iso = cost(yte, p_test_iso)

    # trivial policies
    c_always_rerun = cost(yte, np.ones_like(yte, dtype=float))   # pred=1 everywhere
    c_always_esc = cost(yte, np.zeros_like(yte, dtype=float))    # pred=0 everywhere

    print(f"  uncalibrated cost = {c_unc:.1f}  (paper 765.4)")
    print(f"  isotonic     cost = {c_iso:.1f}  (paper 496.9)")
    print(f"  always-rerun cost = {c_always_rerun:.1f}  (paper 765.4)")
    print(f"  always-escal cost = {c_always_esc:.1f}  (paper 648.0)")


if __name__ == "__main__":
    main()
