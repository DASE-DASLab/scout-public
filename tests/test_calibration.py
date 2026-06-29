from __future__ import annotations

import numpy as np

from state_triage.calibration.calibrators import (
    BetaCalibrator,
    IsotonicCalibrator,
    PlattSigmoidCalibrator,
)
from state_triage.calibration.selection import analytic_tau_star, crossfit_ucb_cost, decision_cost_at_tau, select_calibrator_by_cost_ucb
from state_triage.calibration.selection import should_disable_weighting


def _toy_data(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    p = np.clip(rng.uniform(0.02, 0.98, size=200).astype(float), 1e-6, 1.0 - 1e-6)
    # A mildly miscalibrated label generator (higher p => higher y).
    y = (rng.random(size=200) < (0.15 + 0.7 * p)).astype(int)
    return p, y


def test_platt_sigmoid_is_monotone_on_positive_signal() -> None:
    p, y = _toy_data(seed=1)
    cal = PlattSigmoidCalibrator()
    m = cal.fit(p, y)
    assert float(m.coef_.reshape(-1)[0]) > 0.0
    out = cal.apply(m, p)
    assert out.shape == p.shape
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0

    order = np.argsort(p)
    # With a positive coefficient and a sigmoid link, calibrated p should be non-decreasing in p.
    diffs = np.diff(out[order])
    assert float(diffs.min()) >= -1e-9


def test_isotonic_and_beta_output_in_unit_interval() -> None:
    p, y = _toy_data(seed=2)
    for cal in [IsotonicCalibrator(), BetaCalibrator()]:
        m = cal.fit(p, y)
        out = cal.apply(m, p)
        assert out.shape == p.shape
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0


def test_crossfit_ucb_cost_returns_finite() -> None:
    p, y = _toy_data(seed=3)
    tau = analytic_tau_star(c_fp=1.0, c_fn=8.0, c_auto=0.15)
    s = crossfit_ucb_cost(
        PlattSigmoidCalibrator(),
        p,
        y,
        tau,
        c_fp=1.0,
        c_fn=8.0,
        c_auto=0.15,
        repeats=10,
        seed=0,
    )
    assert np.isfinite(s.mean)
    assert np.isfinite(s.std)
    assert np.isfinite(s.ucb)


def test_crossfit_ucb_cost_kappa_scales_uncertainty_penalty() -> None:
    p, y = _toy_data(seed=30)
    tau = analytic_tau_star(c_fp=1.0, c_fn=8.0, c_auto=0.15)
    s0 = crossfit_ucb_cost(
        PlattSigmoidCalibrator(),
        p,
        y,
        tau,
        c_fp=1.0,
        c_fn=8.0,
        c_auto=0.15,
        kappa=0.0,
        repeats=20,
        seed=0,
    )
    s2 = crossfit_ucb_cost(
        PlattSigmoidCalibrator(),
        p,
        y,
        tau,
        c_fp=1.0,
        c_fn=8.0,
        c_auto=0.15,
        kappa=2.0,
        repeats=20,
        seed=0,
    )
    assert np.isfinite(s0.mean) and np.isfinite(s0.std) and np.isfinite(s0.ucb)
    assert np.isfinite(s2.mean) and np.isfinite(s2.std) and np.isfinite(s2.ucb)
    assert abs(s0.ucb - s0.mean) < 1e-9
    assert abs(s2.ucb - (s2.mean + 2.0 * s2.std)) < 1e-9
    assert s2.ucb >= s0.ucb


def test_crossfit_ucb_cost_skips_single_class_fit_splits() -> None:
    # Highly imbalanced small-n calibration windows can yield single-class half splits.
    # crossfit_ucb_cost should skip those repeats rather than raising.
    rng = np.random.default_rng(0)
    p = np.clip(rng.uniform(0.02, 0.98, size=50).astype(float), 1e-6, 1.0 - 1e-6)
    y = np.zeros(50, dtype=int)
    y[:4] = 1  # 8% positives
    tau = analytic_tau_star(c_fp=1.0, c_fn=8.0, c_auto=0.15)
    s = crossfit_ucb_cost(
        PlattSigmoidCalibrator(),
        p,
        y,
        tau,
        c_fp=1.0,
        c_fn=8.0,
        c_auto=0.15,
        repeats=100,
        seed=0,
    )
    assert np.isfinite(s.mean)
    assert np.isfinite(s.std)
    assert np.isfinite(s.ucb)


def test_select_calibrator_by_cost_ucb_smoke() -> None:
    p, y = _toy_data(seed=4)
    tau = analytic_tau_star(c_fp=1.0, c_fn=8.0, c_auto=0.15)
    cands = [PlattSigmoidCalibrator(), IsotonicCalibrator(), BetaCalibrator()]
    chosen, diag = select_calibrator_by_cost_ucb(
        cands,
        p,
        y,
        tau,
        c_fp=1.0,
        c_fn=8.0,
        c_auto=0.15,
        repeats=10,
        seed=0,
    )
    assert chosen.name in {c.name for c in cands}
    assert diag["chosen"] == chosen.name

    # The chosen calibrator should produce a finite decision cost on the same data.
    m = chosen.fit(p, y)
    phat = chosen.apply(m, p)
    cost = decision_cost_at_tau(y, phat, tau, c_fp=1.0, c_fn=8.0, c_auto=0.15)
    assert np.isfinite(cost)


def test_should_disable_weighting_allows_mid_auc_good_ess() -> None:
    stats = {
        "domain_auc": 0.70,
        "w_p95": 2.0,
        "w_median": 1.0,
        "ess": 900.0,
        "n_cal": 1000.0,
        "clip_low": 0.05,
        "clip_high": 20.0,
    }
    assert should_disable_weighting(stats, auc_gate=0.8, ess_frac=0.5) is False


def test_should_disable_weighting_high_auc_saturated_weights_disables() -> None:
    stats = {
        "domain_auc": 0.90,
        "w_p95": 0.05,  # at clip_low => saturated
        "w_median": 1.0,
        "ess": 900.0,
        "n_cal": 1000.0,
        "clip_low": 0.05,
        "clip_high": 20.0,
    }
    assert should_disable_weighting(stats, auc_gate=0.8, ess_frac=0.5) is True
