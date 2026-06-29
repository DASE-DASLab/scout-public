from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zz = np.clip(z.astype(float), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-zz))


def _expanded_hazard_design(
    x: np.ndarray,
    time_to_event: np.ndarray,
    event_observed: np.ndarray,
    *,
    r_obs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand (episode-level) examples into (episode, time) rows for discrete hazard fitting.

    Each episode i contributes rows for t = 1..T_i, where T_i is the observed time or censoring time.
    The binary label is 1 only at the event time (if the event is observed), otherwise 0.
    """
    if r_obs <= 0:
        raise ValueError("r_obs must be positive")

    x = np.asarray(x, dtype=float)
    t = np.asarray(time_to_event, dtype=int)
    e = np.asarray(event_observed, dtype=int)
    if x.ndim != 2:
        raise ValueError("x must be 2D (n, d)")
    n = x.shape[0]
    if t.shape != (n,) or e.shape != (n,):
        raise ValueError("time_to_event and event_observed must have shape (n,)")
    if np.any(t < 1) or np.any(t > int(r_obs)):
        raise ValueError("time_to_event values must be within [1, r_obs]")
    if np.any((e != 0) & (e != 1)):
        raise ValueError("event_observed must be binary (0/1)")

    d = x.shape[1]
    rows: list[np.ndarray] = []
    y: list[int] = []
    for i in range(n):
        Ti = int(t[i])
        Ei = int(e[i])
        # Strict discrete-time hazard: rows exist only up to the observed/censor time.
        for tt in range(1, Ti + 1):
            # One-hot attempt intercept (no global intercept in the logistic model).
            time_oh = np.zeros(int(r_obs), dtype=float)
            time_oh[tt - 1] = 1.0
            rows.append(np.concatenate([x[i], time_oh]))
            y.append(1 if (Ei == 1 and tt == Ti) else 0)
    if not rows:
        # No rows means n==0; keep shapes consistent.
        return np.zeros((0, d + int(r_obs)), dtype=float), np.zeros((0,), dtype=int)

    return np.vstack(rows).astype(float), np.asarray(y, dtype=int)


@dataclass(frozen=True, slots=True)
class DiscreteHazardModel:
    """A lightweight discrete-time hazard model.

    The model fits a logistic hazard per attempt:
        h_t(x) = sigmoid(beta^T x + alpha_t),
    where alpha_t is an attempt-specific intercept (t in 1..r_obs).

    For probabilities beyond r_obs, we provide a simple, explicit extrapolation:
    carry forward the last attempt's hazard (t=r_obs) for t>r_obs.
    This is a pragmatic baseline used in rerun-budget censoring experiments.
    """

    r_obs: int
    scaler: StandardScaler | None
    beta: np.ndarray  # (d,)
    alpha: np.ndarray  # (r_obs,)

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        time_to_event: np.ndarray,
        event_observed: np.ndarray,
        *,
        r_obs: int,
        C: float = 0.5,
        max_iter: int = 4000,
        seed: int = 42,
    ) -> "DiscreteHazardModel":
        x = np.asarray(x, dtype=float)
        if x.ndim != 2:
            raise ValueError("x must be 2D (n, d)")

        scaler: StandardScaler | None = None
        x_s = x
        if x.shape[1] > 0:
            scaler = StandardScaler()
            x_s = scaler.fit_transform(x)

        x_exp, y_exp = _expanded_hazard_design(
            x_s,
            np.asarray(time_to_event, dtype=int),
            np.asarray(event_observed, dtype=int),
            r_obs=int(r_obs),
        )
        d = x_s.shape[1]
        clf = LogisticRegression(
            C=float(C),
            max_iter=int(max_iter),
            solver="lbfgs",
            fit_intercept=False,
            random_state=int(seed),
        )
        clf.fit(x_exp, y_exp)
        coef = clf.coef_.reshape(-1).astype(float)
        beta = coef[:d].copy()
        alpha = coef[d:].copy()
        if alpha.shape != (int(r_obs),):
            raise RuntimeError("Unexpected hazard coefficient shape; check design matrix construction.")
        return cls(r_obs=int(r_obs), scaler=scaler, beta=beta, alpha=alpha)

    def predict_hazards(self, x: np.ndarray, *, r_target: int) -> np.ndarray:
        """Return per-attempt hazard probabilities of shape (n, r_target)."""
        if r_target <= 0:
            raise ValueError("r_target must be positive")
        x = np.asarray(x, dtype=float)
        if x.ndim != 2:
            raise ValueError("x must be 2D (n, d)")
        if x.shape[1] != int(self.beta.shape[0]):
            raise ValueError("x has incompatible feature dimension")

        x_s = x if self.scaler is None else self.scaler.transform(x)
        z = x_s @ self.beta

        r_obs = int(self.r_obs)
        rt = int(r_target)
        hazards = np.zeros((len(x_s), rt), dtype=float)
        for t in range(1, min(rt, r_obs) + 1):
            hazards[:, t - 1] = _sigmoid(z + float(self.alpha[t - 1]))
        if rt > r_obs:
            last = hazards[:, r_obs - 1] if r_obs >= 1 else _sigmoid(z)
            hazards[:, r_obs:] = last.reshape(-1, 1)
        return hazards

    def predict_anypass_proba(self, x: np.ndarray, *, r_target: int) -> np.ndarray:
        """Predict P(any pass within r_target attempts) for each example."""
        h = self.predict_hazards(x, r_target=int(r_target))
        surv = np.prod(1.0 - h, axis=1)
        return np.clip(1.0 - surv, 0.0, 1.0)

