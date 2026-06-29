"""Rerun-budget censoring + posterior-soft, validated on a PUBLISHED dataset.

Dataset: Gruber et al., "An Empirical Study of Flaky Tests in Python" (ICST 2021),
Zenodo 4450435 (TestsOverview.csv; CC-BY-4.0). Each test was rerun ~180-200x in a
fixed order; we use the per-test pass/fail counts as a real rerun pool. This is
the real-data analog of SCOUT's synthetic rerun-budget study (no simulator).

Population: failure episodes = a test that failed >=1 time with pool >= 8.
Oracle flaky (any-pass label at the full budget) = the test passes at least once
in its pool (i.e. it is intermittent). Persistent = never passes.

(1) Censoring curve: for a finite rerun budget R, the naive any-pass label
    mislabels a flaky failure as persistent iff its first R reruns all fail.
    For a test with F fails out of N=P+F runs this probability is
    P(all-fail in R) = prod_{i=0}^{R-1} (F-i)/(N-i)  (hypergeometric, no pass).
    We report the mean over oracle-flaky episodes -> the fraction of real flaky
    failures that a budget-R policy cannot observe.

(2) Posterior-soft calibration: simulate observing R=3 reruns (nested in an R'=8
    oracle draw) and compare the naive censored label vs the posterior-soft target
    (empirical-Bayes Beta prior) against the oracle y8, by ECE/Brier.

Output: experiments/out/gruber_rerun.csv, paper/assets/tables/table_gruber_*.tex
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from _common import ece

OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
TAB = Path(__file__).resolve().parents[1] / "paper" / "assets" / "tables"
CSV = Path("/tmp/gruber.csv")

R_OBS, R_ORACLE = 3, 8
BUDGETS = [1, 2, 3, 4, 5, 8]
N_SEEDS = 50


def brier(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


def fit_eb_beta(q: np.ndarray) -> tuple[float, float]:
    q = q[(q >= 0) & (q <= 1)]
    m, v = float(q.mean()), float(q.var())
    if v <= 1e-9 or v >= m * (1 - m):
        v = max(1e-6, min(v, m * (1 - m) * 0.99))
    common = m * (1 - m) / v - 1.0
    return max(1e-3, m * common), max(1e-3, (1 - m) * common)


def soft_target_allfail(a: float, b: float, R: int, Rp: int) -> float:
    bb = b + R
    prod = 1.0
    for j in range(Rp - R):
        prod *= (bb + j) / (a + bb + j)
    return 1.0 - prod


def censor_prob(F: np.ndarray, N: np.ndarray, R: int) -> np.ndarray:
    """P(all-fail in first R reruns) per test, hypergeometric (no replacement)."""
    p = np.ones(len(F), dtype=float)
    for i in range(R):
        p *= np.clip(F - i, 0, None) / np.clip(N - i, 1, None)
    return p


GRUBER_URL = "https://zenodo.org/api/records/4450435/files/TestsOverview.csv/content"


def main() -> None:
    if not CSV.exists():
        import urllib.request
        print(f"downloading Gruber dataset (249MB) -> {CSV} ...")
        urllib.request.urlretrieve(GRUBER_URL, CSV)
    cols = ["Passed_sameOrder", "Failed_sameOrder", "Error_sameOrder", "#Runs_sameOrder"]
    df = pd.read_csv(CSV, usecols=cols, low_memory=True)
    P = df["Passed_sameOrder"].fillna(0).astype(int).to_numpy()
    F = (df["Failed_sameOrder"].fillna(0) + df["Error_sameOrder"].fillna(0)).astype(int).to_numpy()
    N = P + F

    fail = (F >= 1) & (N >= R_ORACLE)
    P, F, N = P[fail], F[fail], N[fail]
    flaky = P >= 1                      # oracle: passes somewhere in the pool
    n_ep, n_flaky = len(P), int(flaky.sum())
    print(f"failure episodes={n_ep}  oracle-flaky={n_flaky} ({n_flaky/n_ep:.3f})  "
          f"median pool={int(np.median(N))}")

    # (1) censoring curve over oracle-flaky episodes
    Ff, Nf = F[flaky], N[flaky]
    curve = []
    for R in BUDGETS:
        c = float(censor_prob(Ff, Nf, R).mean())
        curve.append((R, c))
        print(f"  budget R={R}: {c:.1%} of real flaky failures censored (mislabeled persistent)")

    # (2) posterior-soft calibration vs oracle y8 (full failure population)
    a, b = fit_eb_beta(P / N)
    print(f"EB Beta prior a={a:.3f} b={b:.3f} (mean {a/(a+b):.4f})")
    rng = np.random.default_rng(0)
    orc, nai, sof = [], [], []
    for _ in range(N_SEEDS):
        k3 = rng.hypergeometric(np.maximum(P, 0), np.maximum(F, 0), R_OBS)
        k5 = rng.hypergeometric(np.maximum(P - k3, 0), np.maximum(F - (R_OBS - k3), 0), R_ORACLE - R_OBS)
        orc.append(((k3 + k5) >= 1).astype(int))
        nai.append((k3 >= 1).astype(float))
        sof.append(np.where(k3 >= 1, 1.0, soft_target_allfail(a, b, R_OBS, R_ORACLE)))
    orc = np.concatenate(orc); nai = np.concatenate(nai); sof = np.concatenate(sof)
    cens3 = float(((orc == 1) & (nai == 0)).sum() / max(1, (orc == 1).sum()))
    cal = {
        "naive_ece": round(ece(orc, nai), 4), "naive_brier": round(brier(orc, nai), 4),
        "soft_ece": round(ece(orc, sof), 4), "soft_brier": round(brier(orc, sof), 4),
        "censoring_R3": round(cens3, 4),
    }
    print(f"\ncalibration vs oracle y8 (R=3 obs): {cal}")

    pd.DataFrame([{"R": r, "censored_frac": round(c, 4)} for r, c in curve]).to_csv(
        OUT / "gruber_rerun.csv", index=False)

    # Table: censoring curve
    lines = [r"\begin{tabular}{lrrrrrr}\toprule",
             r"Rerun budget $R$ & " + " & ".join(str(r) for r, _ in curve) + r" \\",
             r"\midrule",
             r"Flaky failures censored (\%) & " +
             " & ".join(f"{c*100:.1f}" for _, c in curve) + r" \\",
             r"\bottomrule\end{tabular}"]
    (TAB / "table_gruber_censoring.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {TAB/'table_gruber_censoring.tex'}")
    print(f"(meta) n_ep={n_ep} n_flaky={n_flaky} a={a:.4f} b={b:.4f} cal={cal}")


if __name__ == "__main__":
    main()
