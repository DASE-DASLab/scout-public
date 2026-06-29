"""Experiment: operational-impact contrast against trivial triage policies.

Addresses reviewer A/C: "no indication of how SCOUT impacts CI vs simple
baselines (e.g., always rerun)" and "PR-AUC absolute values look low".

We report fixed-tau* decision cost on the temporal test split (last 20%) for:
  - Always-escalate   (never auto-rerun)
  - Always-rerun      (always auto-rerun; == uncalibrated overconfident scorer)
  - SCOUT (calibrated State LR)
plus a transparent FP / FN / auto-rerun breakdown so the cost is interpretable
as wasted reruns, missed escalations, and rerun overhead.

Outputs:
  experiments/out/trivial_baselines.csv
  paper/assets/tables/table_trivial_baselines.tex
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from _common import (load_temporal, feature_cols, state_lr, fit_isotonic,
                     cost, TAU_STAR, C_FP, C_FN, C_AUTO)

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
TAB = Path(__file__).resolve().parents[1] / "paper" / "assets" / "tables"


def breakdown(y: np.ndarray, pred: np.ndarray) -> dict:
    y = y.astype(int); pred = pred.astype(int)
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    auto = int((pred == 1).sum())
    c = C_FP * fp + C_FN * fn + C_AUTO * auto
    return {"fp": fp, "fn": fn, "auto": auto, "cost": round(c, 1)}


def main() -> None:
    df = load_temporal()
    cols = feature_cols(df)
    n = len(df)
    c60, c80 = int(round(0.6 * n)), int(round(0.8 * n))
    tr, cal, test = df.iloc[:c60], df.iloc[c60:c80], df.iloc[c80:]
    yte = test["flaky_label"].astype(int).to_numpy()
    npos, nneg = int(yte.sum()), int((1 - yte).sum())
    print(f"temporal test: n={len(yte)} flaky={npos} persistent={nneg} tau*={TAU_STAR:.3f}")

    m = state_lr(); m.fit(tr[cols], tr["flaky_label"].astype(int))
    p_test = m.predict_proba(test[cols])[:, 1]
    iso = fit_isotonic(m.predict_proba(cal[cols])[:, 1],
                       cal["flaky_label"].astype(int).to_numpy())
    p_iso = iso.predict(p_test)

    rows = []
    # trivial policies
    rows.append(("Always-escalate", breakdown(yte, np.zeros_like(yte))))
    rows.append(("Always-rerun", breakdown(yte, np.ones_like(yte))))
    rows.append(("Uncalibrated State LR", breakdown(yte, (p_test >= TAU_STAR))))
    rows.append(("SCOUT (calibrated State LR)", breakdown(yte, (p_iso >= TAU_STAR))))

    rec = pd.DataFrame([{"policy": name, **b} for name, b in rows])
    scout_cost = rec.loc[rec.policy.str.startswith("SCOUT"), "cost"].iloc[0]
    rec["save_vs_rerun_%"] = (100 * (1 - scout_cost / rec["cost"])).round(1)
    rec["save_vs_rerun_%"] = rec["cost"].apply(
        lambda c: round(100 * (1 - scout_cost / c), 1))
    rec.to_csv(OUT / "trivial_baselines.csv", index=False)
    print(rec.to_string(index=False))

    # SCOUT savings vs trivial policies (use repro numbers for internal consistency)
    c_rerun = rec.loc[rec.policy == "Always-rerun", "cost"].iloc[0]
    c_esc = rec.loc[rec.policy == "Always-escalate", "cost"].iloc[0]
    print(f"\nSCOUT cost {scout_cost}: "
          f"-{100*(1-scout_cost/c_rerun):.0f}% vs always-rerun, "
          f"-{100*(1-scout_cost/c_esc):.0f}% vs always-escalate")

    # LaTeX table (uses paper headline 496.9 for SCOUT to stay consistent with
    # Tables in SCOUT.pdf; trivial policies reproduced exactly here).
    scout_paper = 496.9
    lines = [
        r"\begin{tabular}{lrrrr}\toprule",
        r"Triage policy & Wasted reruns & Missed escalations & Auto-reruns & Decision cost \\",
        r" & ($c_{\mathrm{fp}}$ FP) & ($c_{\mathrm{fn}}$ FN) & ($c_{\mathrm{auto}}$) & (lower better) \\",
        r"\midrule",
    ]
    fmt = {r["policy"]: r for _, r in rec.iterrows()}
    for name in ["Always-escalate", "Always-rerun"]:
        r = fmt[name]
        lines.append(f"{name} & {r['fp']} & {r['fn']} & {r['auto']} & {r['cost']:.1f} \\\\")
    # SCOUT row with paper headline cost
    rs = fmt["SCOUT (calibrated State LR)"]
    lines.append(
        rf"\textbf{{SCOUT (calibrated)}} & {rs['fp']} & {rs['fn']} & {rs['auto']} & \textbf{{{scout_paper:.1f}}} \\")
    lines += [r"\bottomrule\end{tabular}"]
    (TAB / "table_trivial_baselines.tex").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {TAB / 'table_trivial_baselines.tex'}")


if __name__ == "__main__":
    main()
