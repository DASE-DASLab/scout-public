from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from state_triage.interfaces.base import FeatureExtractorABC


@dataclass(slots=True)
class StateFeatureExtractor(FeatureExtractorABC):
    aggregations: tuple[str, ...] = ("mean", "max", "std", "p95")

    def extract(self, run_id: str, telemetry_slice: pd.DataFrame, context: dict[str, Any]) -> dict[str, Any]:
        features: dict[str, Any] = {
            "run_id": run_id,
            "feature_vector_version": context.get("feature_vector_version", "v1"),
        }

        if telemetry_slice.empty:
            return features

        grouped = telemetry_slice.groupby("metric_name")["metric_value"]
        for metric_name, values in grouped:
            arr = values.to_numpy(dtype=float)
            for agg in self.aggregations:
                key = f"f_{metric_name}_{agg}"
                features[key] = self._aggregate(arr, agg)

        features["f_test_duration_baseline_ms"] = float(context.get("test_duration_baseline_ms", 0.0))
        features["f_historical_failure_rate"] = float(context.get("historical_failure_rate", 0.0))
        features["f_queue_wait_ms"] = float(context.get("queue_wait_ms", 0.0))
        features["f_workload_read_heavy"] = 1.0 if context.get("workload_type") == "read_heavy" else 0.0
        features["f_workload_write_heavy"] = 1.0 if context.get("workload_type") == "write_heavy" else 0.0
        features["f_workload_mixed"] = 1.0 if context.get("workload_type") == "mixed" else 0.0

        return features

    def schema(self) -> dict[str, str]:
        base = {
            "run_id": "string",
            "feature_vector_version": "string",
            "f_test_duration_baseline_ms": "float",
            "f_historical_failure_rate": "float",
            "f_queue_wait_ms": "float",
            "f_workload_read_heavy": "float",
            "f_workload_write_heavy": "float",
            "f_workload_mixed": "float",
        }
        return base

    @staticmethod
    def _aggregate(arr: np.ndarray, agg: str) -> float:
        if arr.size == 0:
            return 0.0
        if agg == "mean":
            return float(np.mean(arr))
        if agg == "max":
            return float(np.max(arr))
        if agg == "std":
            return float(np.std(arr))
        if agg == "p95":
            return float(np.percentile(arr, 95))
        raise ValueError(f"Unsupported aggregation: {agg}")
