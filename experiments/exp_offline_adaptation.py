"""Experiment (metareview-3): sensitivity of lightweight models to offline adaptation.

The metareview's third decisive concern: "concerns regarding the sensitivity of
the lightweight models to offline adaptation."

We run a walk-forward (rolling) evaluation under concept drift on the temporally
sorted synthetic benchmark (train 50% / calib 10% / test 10%, step 10%) and
measure, for several model families, fixed-tau* decision cost under three
calibrator-refresh cadences:
  - refresh : refit the calibrator on the most recent calibration window each step
  - every-2 : refit the calibrator only every 2nd step (intermediate cadence)
  - stale   : fit the calibrator once on the first window and never update it

Two questions:
  (Q-cadence) How much does decision cost degrade as the calibrator goes stale?
  (Q-model)   Are lightweight models (State LR) MORE sensitive to adaptation
              staleness than heavier trees (HistGB / RF / LightGBM)?

We report per-model: mean refresh cost, mean stale cost, the worst-window
stale-minus-refresh gap, and the std of refresh cost across windows (stability).

Outputs:
  experiments/out/offline_adaptation_windows.csv   (per model x window)
  experiments/out/offline_adaptation_summary.csv   (per model)
  paper/assets/tables/table_offline_adaptation.tex
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from _common import (load_temporal, feature_cols, state_lr, fit_isotonic,
                     cost, TAU_STAR)

OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
TAB = Path(__file__).resolve().parents[1] / "paper" / "assets" / "tables"

try:
    from lightgbm import LGBMClassifier
    HAVE_LGBM = True
except Exception:
    HAVE_LGBM = False


def make_model(name: str):
    if name == "State LR":
        return state_lr()
    if name == "HistGB":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                              max_iter=300, random_state=42)
    if name == "RF":
        return RandomForestClassifier(n_estimators=400, max_depth=12,
                                      min_samples_leaf=4, random_state=42,
                                      n_jobs=-1, class_weight="balanced_subsample")
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=220, learning_rate=0.05, num_leaves=31,
                             subsample=0.85, colsample_bytree=0.8, random_state=42,
                             n_jobs=-1, verbosity=-1)
    raise ValueError(name)


def run_model(name: str, df: pd.DataFrame, cols: list[str]):
    n = len(df)
    step = int(round(0.10 * n))
    train_w, cal_w, test_w = 5 * step, step, step
    # window start positions (in units of step) such that train+cal+test fits
    starts = []
    s = 0
    while s + train_w + cal_w + test_w <= n:
        starts.append(s)
        s += step
    rows = []
    iso_stale = None  # fit once on first window
    for wi, s in enumerate(starts):
        tr = df.iloc[s: s + train_w]
        cal = df.iloc[s + train_w: s + train_w + cal_w]
        test = df.iloc[s + train_w + cal_w: s + train_w + cal_w + test_w]
        ytr = tr["flaky_label"].astype(int)
        ycal = cal["flaky_label"].astype(int).to_numpy()
        yte = test["flaky_label"].astype(int).to_numpy()

        m = make_model(name)
        m.fit(tr[cols], ytr)
        p_cal = m.predict_proba(cal[cols])[:, 1]
        p_te = m.predict_proba(test[cols])[:, 1]

        iso_refresh = fit_isotonic(p_cal, ycal)
        if wi == 0:
            iso_stale = iso_refresh
        # (every-2 cadence is computed in main's second pass)

        rows.append({
            "model": name, "window": wi, "n_test": len(yte),
            "cost_uncal": round(cost(yte, p_te), 1),
            "cost_refresh": round(cost(yte, iso_refresh.predict(p_te)), 1),
            "cost_stale": round(cost(yte, iso_stale.predict(p_te)), 1),
            "p_te": p_te, "yte": yte,  # kept for every-2 pass
            "iso_refresh": iso_refresh,
        })
    return rows


def main() -> None:
    df = load_temporal()
    cols = feature_cols(df)
    models = ["State LR", "HistGB", "RF"] + (["LightGBM"] if HAVE_LGBM else [])

    all_rows = []
    summary = []
    for name in models:
        rows = run_model(name, df, cols)
        # second pass for every-2 cadence (refresh only on even windows)
        last_iso = None
        for r in rows:
            if r["window"] % 2 == 0:
                last_iso = r["iso_refresh"]
            r["cost_every2"] = round(cost(r["yte"], last_iso.predict(r["p_te"])), 1)
        for r in rows:
            all_rows.append({k: r[k] for k in
                             ["model", "window", "n_test", "cost_uncal",
                              "cost_refresh", "cost_every2", "cost_stale"]})
        ref = np.array([r["cost_refresh"] for r in rows])
        sta = np.array([r["cost_stale"] for r in rows])
        e2 = np.array([r["cost_every2"] for r in rows])
        summary.append({
            "model": name,
            "mean_uncal": round(float(np.mean([r["cost_uncal"] for r in rows])), 1),
            "mean_refresh": round(float(ref.mean()), 1),
            "mean_every2": round(float(e2.mean()), 1),
            "mean_stale": round(float(sta.mean()), 1),
            "worst_stale_gap": round(float((sta - ref).max()), 1),
            "std_refresh": round(float(ref.std(ddof=0)), 1),
        })

    wdf = pd.DataFrame(all_rows)
    sdf = pd.DataFrame(summary)
    wdf.to_csv(OUT / "offline_adaptation_windows.csv", index=False)
    sdf.to_csv(OUT / "offline_adaptation_summary.csv", index=False)
    print("=== per-window (State LR, to compare vs table19) ===")
    print(wdf[wdf.model == "State LR"].to_string(index=False))
    print("\n=== summary across models ===")
    print(sdf.to_string(index=False))

    # LaTeX summary table
    lines = [
        r"\begin{tabular}{lrrrrr}\toprule",
        r"Model & Uncal & Refresh & Every-2 & Stale & Worst stale$-$refresh \\",
        r"\midrule",
    ]
    for _, r in sdf.iterrows():
        bold = r["model"] == "State LR"
        nm = rf"\textbf{{{r['model']}}}" if bold else r["model"]
        lines.append(
            f"{nm} & {r['mean_uncal']:.1f} & {r['mean_refresh']:.1f} & "
            f"{r['mean_every2']:.1f} & {r['mean_stale']:.1f} & {r['worst_stale_gap']:.1f} \\\\")
    lines += [r"\bottomrule\end{tabular}"]
    (TAB / "table_offline_adaptation.tex").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {TAB / 'table_offline_adaptation.tex'}")


if __name__ == "__main__":
    main()
