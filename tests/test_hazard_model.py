import numpy as np

from state_triage.censoring.hazard import DiscreteHazardModel


def test_hazard_model_recovers_simple_time_intercepts() -> None:
    # Build a toy population with known discrete hazards:
    # - 50% event at t=1
    # - of survivors, 50% event at t=2
    # - no events at t=3 (right-censored)
    n = 100
    x = np.zeros((n, 0), dtype=float)  # no covariates; only time intercepts matter
    time_to_event = np.array([1] * 50 + [2] * 25 + [3] * 25, dtype=int)
    event_observed = np.array([1] * 75 + [0] * 25, dtype=int)

    m = DiscreteHazardModel.fit(
        x,
        time_to_event,
        event_observed,
        r_obs=3,
        C=1000.0,  # weak regularization to approximate MLE
        max_iter=8000,
        seed=42,
    )

    hazards = m.predict_hazards(x, r_target=3)
    h1 = float(hazards[0, 0])
    h2 = float(hazards[0, 1])
    h3 = float(hazards[0, 2])

    assert abs(h1 - 0.5) < 0.07
    assert abs(h2 - 0.5) < 0.07
    assert h3 < 0.10

    p3 = m.predict_anypass_proba(x, r_target=3)
    assert p3.shape == (n,)
    assert abs(float(np.mean(p3)) - 0.75) < 0.07

    # Carry-forward beyond r_obs should not reduce any-pass probability.
    p5 = m.predict_anypass_proba(x, r_target=5)
    assert p5.shape == (n,)
    assert float(np.min(p5 - p3)) >= -1e-9

