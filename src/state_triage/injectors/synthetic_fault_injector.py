from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from state_triage.domain.enums import FaultType
from state_triage.interfaces.base import FaultInjectorABC


@dataclass(slots=True)
class FaultSpec:
    fault_type: FaultType
    severity_level: int
    params: dict[str, Any]


class SyntheticFaultInjector(FaultInjectorABC):
    """Generates controllable synthetic fault events for each run."""

    def __init__(self, seed: int, fault_weights: dict[str, float]) -> None:
        self.rng = np.random.default_rng(seed)
        self.fault_types = [FaultType(key) for key in fault_weights]
        self.fault_values = [ft.value for ft in self.fault_types]
        weights = np.array([fault_weights[val] for val in self.fault_values], dtype=float)
        self.weights = weights / weights.sum()

    def health_check(self) -> bool:
        return True

    def apply(self, event: dict[str, Any]) -> dict[str, Any]:
        selected = str(self.rng.choice(self.fault_values, p=self.weights))
        fault_type = FaultType(selected)
        severity_level = int(self.rng.integers(1, 4))
        params = self._params_for_fault(fault_type, severity_level)

        start = event["start_time_utc"] + timedelta(seconds=int(self.rng.integers(5, 40)))
        duration = int(self.rng.integers(15, 90))
        end = start + timedelta(seconds=duration)

        return {
            "event_id": event["event_id"],
            "run_id": event["run_id"],
            "fault_type": fault_type.value,
            "severity_level": severity_level,
            "start_time_utc": start,
            "end_time_utc": end,
            "params_json": params,
        }

    def rollback(self, event: dict[str, Any]) -> None:
        _ = event

    def _params_for_fault(self, fault_type: FaultType, severity_level: int) -> dict[str, Any]:
        if fault_type == FaultType.NONE:
            return {"impact": 0.0}
        if fault_type == FaultType.NETWORK_DELAY:
            return {"delay_ms": int(10 * severity_level * self.rng.uniform(1.0, 1.7))}
        if fault_type == FaultType.PACKET_LOSS:
            return {"loss_pct": float(round(0.4 * severity_level * self.rng.uniform(0.8, 1.6), 3))}
        if fault_type == FaultType.CPU_PRESSURE:
            return {"target_cpu_pct": int(45 + 15 * severity_level)}
        if fault_type == FaultType.DISK_IO_NOISE:
            return {"extra_latency_ms": int(4 * severity_level * self.rng.uniform(1.0, 2.5))}
        if fault_type == FaultType.LEADER_CHANGE:
            return {"leader_changes": int(max(1, severity_level - 1 + self.rng.integers(0, 3)))}
        return {"impact": float(severity_level)}


def new_fault_event(run_id: str, idx: int, start_time_utc: datetime | None = None) -> dict[str, Any]:
    ts = start_time_utc or datetime.now(UTC)
    return {
        "event_id": f"fe_{idx:08d}",
        "run_id": run_id,
        "start_time_utc": ts,
    }
