"""Early-stop censoring: posterior-soft stays valid, direct-q degrades (flips Table VII).

In the paper, the direct-q baseline achieves a slightly LOWER fixed-tau* cost than
posterior-soft, but only when the full pass COUNT over R reruns is observed. Real
CI stops on the first pass (early-stop), so the pass count is censored: a test that
passes at attempt 1 never runs attempts 2..R. We show that under this realistic
early-stop regime direct-q's advantage disappears, while posterior-soft (which uses
only the any-pass label) and the hazard model (which uses only the first-pass time)
are unaffected.

Setup: each of the 3,680 synthetic failures has a true rerun-pass probability q
(artifacts/sim_truth.parquet). We simulate 8 i.i.d. reruns per failure; the first
R=3 are the observed budget, all 8 define the oracle any-pass label y8. We compare
training targets for y8 by ECE / Brier / fixed-tau* cost.

  - Naive            : hard y3 (any-pass in first 3).
  - Posterior-soft   : any-pass(3) + empirical-Bayes Beta posterior (any-pass only).
  - Direct-q (full)  : per-rerun logistic q(x) from ALL 3 observed outcomes; 1-(1-q)^8.
  - Direct-q (early) : per-rerun logistic q(x) from only the attempts actually run
                       under early-stop (up to the first pass); 1-(1-q)^8.
  - Hazard           : discrete-time hazard from first-pass time (early-stop valid).

Output: experiments/out/early_stop.csv, paper/assets/tables/table_early_stop.tex
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from _common import cost, ece, ART
from state_triage.censoring.hazard import DiscreteHazardModel

OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
TAB = Path(__file__).resolve().parents[1] / "paper" / "assets" / "tables"
R_OBS, R_ORACLE = 3, 8


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def fit_eb_beta(k, n):
    """Method-of-moments Beta-Binomial on per-episode (passes k out of n)."""
    q = (k / np.maximum(n, 1)).astype(float)
    m, v = q.mean(), q.var()
    if v <= 1e-9 or v >= m * (1 - m):
        v = max(1e-6, min(v, m * (1 - m) * 0.99))
    c = m * (1 - m) / v - 1.0
    return max(1e-3, m * c), max(1e-3, (1 - m) * c)


def posterior_soft(any3, a, b):
    tail = np.prod([(b + R_OBS + j) / (a + b + R_OBS + j) for j in range(R_ORACLE - R_OBS)])
    return np.where(any3 == 1, 1.0, 1.0 - tail)


def directq(Xtr, att_tr, Xte, attempts):
    """Per-rerun logistic q(x) fit on expanded (attempt, pass) rows; returns 1-(1-q)^8 on test."""
    rows_x, rows_y = [], []
    for xi, outs in zip(Xtr, att_tr):
        for o in outs:
            rows_x.append(xi); rows_y.append(int(o))
    rows_x = np.asarray(rows_x); rows_y = np.asarray(rows_y)
    sc = StandardScaler().fit(rows_x)
    clf = LogisticRegression(C=0.8, max_iter=2000, solver="lbfgs").fit(sc.transform(rows_x), rows_y)
    q = clf.predict_proba(sc.transform(Xte))[:, 1]
    return 1.0 - (1.0 - q) ** R_ORACLE


def main():
    feats = pd.read_parquet(ART / "features.parquet")
    truth = pd.read_parquet(ART / "sim_truth.parquet")[["run_id", "rerun_pass_prob"]]
    df = feats.merge(truth, on="run_id", how="inner")
    cols = [c for c in df.columns if c.startswith("f_")]
    X = df[cols].to_numpy(float)
    q_true = df["rerun_pass_prob"].to_numpy(float)
    rng = np.random.default_rng(7)
    reruns = (rng.random((len(df), R_ORACLE)) < q_true[:, None]).astype(int)  # 8 i.i.d. reruns

    any3 = (reruns[:, :R_OBS].sum(1) > 0).astype(int)
    k3 = reruns[:, :R_OBS].sum(1)
    # first-pass position within R (1..3) or 0 if none
    fp = np.where(any3 == 1, (reruns[:, :R_OBS].argmax(1) + 1), 0)
    oracle8 = (reruns.sum(1) > 0).astype(int)
    print(f"n={len(df)} oracle y8 prevalence={oracle8.mean():.3f} any-pass(3) rate={any3.mean():.3f}")

    tr, te = train_test_split(np.arange(len(df)), test_size=0.3, random_state=0, stratify=oracle8)
    yte = oracle8[te]

    # per-episode observed rerun outcomes for direct-q
    full_tr = [list(reruns[i, :R_OBS]) for i in tr]                       # all 3
    early_tr = [list(reruns[i, :(fp[i] if fp[i] > 0 else R_OBS)]) for i in tr]  # up to first pass

    # EB prior (training only) for posterior-soft
    a, b = fit_eb_beta(k3[tr], np.full(len(tr), R_OBS))

    rows = []
    rows.append(("Naive (hard $y_3$)", any3[te].astype(float), "n/a"))
    rows.append(("Posterior-soft (ours)", posterior_soft(any3[te], a, b), "early-stop valid"))
    rows.append(("Direct-$q$ (full obs.)", directq(X[tr], full_tr, X[te], None), "needs full count"))
    rows.append(("Direct-$q$ (early-stop)", directq(X[tr], early_tr, X[te], None), "count censored"))
    # hazard: time-to-event = first-pass pos (event) or R (censored); early-stop valid
    tte_tr = np.where(fp[tr] > 0, fp[tr], R_OBS)
    hz = DiscreteHazardModel.fit(X[tr], tte_tr, any3[tr], r_obs=R_OBS)
    rows.append(("Hazard (first-pass time)", hz.predict_anypass_proba(X[te], r_target=R_ORACLE), "early-stop valid"))

    rec = []
    for name, p, note in rows:
        rec.append({"method": name, "ece": round(ece(yte, p), 3), "brier": round(brier(yte, p), 3),
                    "cost": round(cost(yte, p), 1), "note": note})
    out = pd.DataFrame(rec); out.to_csv(OUT / "early_stop.csv", index=False)
    print(out.to_string(index=False))

    lines = [r"\begin{tabular}{llrrr}\toprule",
             r"Training target & Observability & ECE(10) & Brier & Cost@$\tau^\ast$ \\",
             r"\midrule"]
    for r in rec:
        nm = r["method"]; bold = nm.startswith("Posterior-soft")
        cells = f"{r['ece']:.3f} & {r['brier']:.3f} & {r['cost']:.1f}"
        if bold:
            lines.append(rf"\rowcolor{{scoutadapt}}\textbf{{{nm}}} & {r['note']} & \textbf{{{r['ece']:.3f}}} & \textbf{{{r['brier']:.3f}}} & \textbf{{{r['cost']:.1f}}} \\")
        else:
            lines.append(f"{nm} & {r['note']} & {cells} \\\\")
    lines += [r"\bottomrule\end{tabular}"]
    (TAB / "table_early_stop.tex").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {TAB / 'table_early_stop.tex'}")
    print(f"(EB prior a={a:.3f} b={b:.3f})")


if __name__ == "__main__":
    main()
