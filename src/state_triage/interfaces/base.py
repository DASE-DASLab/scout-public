from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import pandas as pd


class TelemetryCollectorABC(ABC):
    @abstractmethod
    def start(self, run_ctx: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def stop(self, run_ctx: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def fetch_window(self, run_id: str, t_start: datetime, t_end: datetime) -> pd.DataFrame:
        raise NotImplementedError


class FaultInjectorABC(ABC):
    @abstractmethod
    def apply(self, event: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def rollback(self, event: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def health_check(self) -> bool:
        raise NotImplementedError


class LabelStrategyABC(ABC):
    @abstractmethod
    def generate_label(self, run_id: str, rerun_results: list[str]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def validate(self, label_record: dict[str, Any]) -> bool:
        raise NotImplementedError


class FeatureExtractorABC(ABC):
    @abstractmethod
    def extract(self, run_id: str, telemetry_slice: pd.DataFrame, context: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def schema(self) -> dict[str, str]:
        raise NotImplementedError


class ModelBackendABC(ABC):
    @abstractmethod
    def fit(self, train_set: tuple[pd.DataFrame, pd.Series], valid_set: tuple[pd.DataFrame, pd.Series] | None = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, batch: pd.DataFrame) -> pd.Series:
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str) -> None:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> "ModelBackendABC":
        raise NotImplementedError


class EvaluatorABC(ABC):
    @abstractmethod
    def compute_metrics(self, y_true: pd.Series, y_pred: pd.Series, y_prob: pd.Series) -> dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def stat_test(self, result_a: pd.Series, result_b: pd.Series) -> dict[str, float]:
        raise NotImplementedError


class ReportBuilderABC(ABC):
    @abstractmethod
    def build_figures(self, inputs: dict[str, Any]) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def build_tables(self, inputs: dict[str, Any]) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def export_summary(self, path: str, payload: dict[str, Any]) -> None:
        raise NotImplementedError
