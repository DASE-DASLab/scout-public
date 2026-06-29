from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zz = np.clip(z.astype(float), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-zz))


def _logit(p: np.ndarray) -> np.ndarray:
    pp = np.clip(p.astype(float), 1e-6, 1.0 - 1e-6)
    return np.log(pp / (1.0 - pp))


def _beta_features(p: np.ndarray) -> np.ndarray:
    pp = np.clip(p.astype(float), 1e-6, 1.0 - 1e-6)
    return np.column_stack([np.log(pp), np.log(1.0 - pp)]).astype(float)


class CalibratorABC(ABC):
    """A post-hoc calibrator mapping uncalibrated scores to probabilities."""

    name: str

    @abstractmethod
    def fit(self, p: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Any:
        raise NotImplementedError

    @abstractmethod
    def apply(self, model: Any, p: np.ndarray) -> np.ndarray:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class PlattSigmoidCalibrator(CalibratorABC):
    """Platt scaling (sigmoid) using a 1D logistic regression on the raw score p.

    Note: In our experiments the base scorer emits probabilities; using p directly matches the
    common "sigmoid calibration" implementation and keeps the mapping monotone when the fitted
    coefficient is positive.
    """

    name: str = "sigmoid"
    max_iter: int = 2000

    def fit(self, p: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> LogisticRegression:
        m = LogisticRegression(max_iter=int(self.max_iter), random_state=42)
        m.fit(p.reshape(-1, 1).astype(float), y.astype(int), sample_weight=sample_weight)
        return m

    def apply(self, model: LogisticRegression, p: np.ndarray) -> np.ndarray:
        return model.predict_proba(p.reshape(-1, 1).astype(float))[:, 1].astype(float)


@dataclass(frozen=True, slots=True)
class IsotonicCalibrator(CalibratorABC):
    name: str = "isotonic"

    def fit(self, p: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> IsotonicRegression:
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p.astype(float), y.astype(float), sample_weight=sample_weight)
        return iso

    def apply(self, model: IsotonicRegression, p: np.ndarray) -> np.ndarray:
        return model.predict(p.astype(float)).astype(float)


@dataclass(frozen=True, slots=True)
class BetaCalibrator(CalibratorABC):
    name: str = "beta"
    max_iter: int = 4000

    def fit(self, p: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> LogisticRegression:
        m = LogisticRegression(max_iter=int(self.max_iter), random_state=42)
        m.fit(_beta_features(p), y.astype(int), sample_weight=sample_weight)
        return m

    def apply(self, model: LogisticRegression, p: np.ndarray) -> np.ndarray:
        return model.predict_proba(_beta_features(p))[:, 1].astype(float)


@dataclass(frozen=True, slots=True)
class CalibrationTreeCalibrator(CalibratorABC):
    name: str = "calib_tree"
    max_depth: int = 3
    min_samples_leaf_frac: float = 0.05
    min_samples_leaf_min: int = 10

    def fit(self, p: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> DecisionTreeRegressor:
        n = int(len(y))
        min_leaf = max(int(self.min_samples_leaf_min), int(self.min_samples_leaf_frac * n))
        tree = DecisionTreeRegressor(
            max_depth=int(self.max_depth),
            min_samples_leaf=int(min_leaf),
            random_state=42,
        )
        tree.fit(p.reshape(-1, 1).astype(float), y.astype(float), sample_weight=sample_weight)
        return tree

    def apply(self, model: DecisionTreeRegressor, p: np.ndarray) -> np.ndarray:
        out = model.predict(p.reshape(-1, 1).astype(float)).astype(float)
        return np.clip(out, 0.0, 1.0)
