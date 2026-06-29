from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from state_triage.interfaces.base import ModelBackendABC


@dataclass
class SklearnModelBackend(ModelBackendABC):
    model_name: str
    params: dict[str, Any] = field(default_factory=dict)
    model: Any | None = None

    def fit(self, train_set: tuple[pd.DataFrame, pd.Series], valid_set: tuple[pd.DataFrame, pd.Series] | None = None) -> None:
        x_train, y_train = train_set
        _ = valid_set
        self.model = self._build_model()
        self.model.fit(x_train, y_train)

    def predict_proba(self, batch: pd.DataFrame) -> pd.Series:
        if self.model is None:
            raise RuntimeError("Model has not been fitted")
        probs = self.model.predict_proba(batch)[:, 1]
        return pd.Series(probs, index=batch.index)

    def save(self, path: str) -> None:
        if self.model is None:
            raise RuntimeError("No model to save")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model_name": self.model_name, "params": self.params, "model": self.model}
        joblib.dump(payload, target)

    @classmethod
    def load(cls, path: str) -> "SklearnModelBackend":
        payload = joblib.load(path)
        backend = cls(model_name=payload["model_name"], params=payload["params"])
        backend.model = payload["model"]
        return backend

    def _build_model(self) -> Any:
        if self.model_name == "lightgbm":
            default = {
                "n_estimators": 220,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "subsample": 0.85,
                "colsample_bytree": 0.8,
                "random_state": 42,
                "n_jobs": -1,
                "verbosity": -1,
            }
            default.update(self.params)
            return LGBMClassifier(**default)

        if self.model_name == "random_forest":
            default = {
                "n_estimators": 400,
                "max_depth": 12,
                "min_samples_leaf": 4,
                "random_state": 42,
                "n_jobs": -1,
                "class_weight": "balanced_subsample",
            }
            default.update(self.params)
            return RandomForestClassifier(**default)

        if self.model_name == "logistic_regression":
            default = {
                "C": 0.8,
                "max_iter": 1200,
                "solver": "lbfgs",
                "class_weight": "balanced",
                "random_state": 42,
            }
            default.update(self.params)
            return make_pipeline(StandardScaler(), LogisticRegression(**default))

        raise ValueError(f"Unsupported model_name: {self.model_name}")
