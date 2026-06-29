from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from state_triage.interfaces.base import TelemetryCollectorABC


SIGMOID_SCALE = {
    "lock_wait_ratio": 0.18,
    "txn_retry_rate": 0.25,
    "deadlock_count": 0.05,
    "raft_leader_changes": 0.14,
    "raft_proposal_latency_p95_ms": 0.03,
    "raft_apply_latency_p95_ms": 0.025,
    "lsm_compaction_pending_mb": 0.015,
    "lsm_write_stall_count": 0.08,
    "lsm_flush_duration_p95_ms": 0.02,
    "cpu_usage_pct": 0.015,
    "io_wait_pct": 0.02,
    "disk_latency_p95_ms": 0.025,
    "network_rtt_p95_ms": 0.03,
    "queue_wait_ms": 0.001,
}


@dataclass(slots=True)
class SyntheticRunState:
    fail_prob: float
    rerun_pass_prob: float
    transient_score: float


class SyntheticTelemetryCollector(TelemetryCollectorABC):
    """Synthetic collector that materializes telemetry windows for each run."""

    def __init__(self, seed: int, nodes: list[str], metric_names: list[str]) -> None:
        self.rng = np.random.default_rng(seed)
        self.nodes = nodes
        self.metric_names = metric_names
        self._store: dict[str, pd.DataFrame] = {}

    def start(self, run_ctx: dict[str, Any]) -> None:
        _ = run_ctx

    def stop(self, run_ctx: dict[str, Any]) -> None:
        _ = run_ctx

    def fetch_window(self, run_id: str, t_start: datetime, t_end: datetime) -> pd.DataFrame:
        if run_id not in self._store:
            return pd.DataFrame(columns=["run_id", "ts_utc", "metric_name", "metric_value", "node_id"])
        data = self._store[run_id]
        mask = (data["ts_utc"] >= t_start) & (data["ts_utc"] <= t_end)
        return data.loc[mask].copy()

    def generate_run(
        self,
        run_id: str,
        start_time_utc: datetime,
        workload_factor: float,
        fault_effect: dict[str, float],
    ) -> tuple[pd.DataFrame, SyntheticRunState]:
        time_points = [start_time_utc + timedelta(seconds=int(offset)) for offset in range(-120, 31, 30)]
        rows: list[dict[str, Any]] = []

        base_noise = self.rng.normal(0.0, 1.0)
        load_level = max(0.5, workload_factor + self.rng.normal(0.0, 0.1))

        for ts in time_points:
            for node_id in self.nodes:
                node_noise = self.rng.normal(0.0, 0.08)
                for metric in self.metric_names:
                    baseline = self._baseline_value(metric, load_level, base_noise)
                    adjusted = baseline + fault_effect.get(metric, 0.0) + node_noise * baseline
                    adjusted = max(0.0, float(adjusted))
                    rows.append(
                        {
                            "run_id": run_id,
                            "ts_utc": ts,
                            "metric_name": metric,
                            "metric_value": adjusted,
                            "node_id": node_id,
                        }
                    )

        telemetry = pd.DataFrame(rows)
        self._store[run_id] = telemetry

        agg = telemetry.groupby("metric_name")["metric_value"].mean().to_dict()
        score_raw = sum(SIGMOID_SCALE.get(metric, 0.0) * value for metric, value in agg.items())
        score_raw += self.rng.normal(0.0, 0.5)

        transient_score = float(1.0 / (1.0 + np.exp(-(score_raw - 8.0) / 3.5)))
        severity = float(fault_effect.get("global_severity", 0.0))
        fail_prob = float(np.clip(0.04 + 0.28 * transient_score + 0.09 * severity, 0.03, 0.92))
        rerun_pass_prob = float(
            np.clip(0.05 + 0.55 * transient_score - 0.17 * severity + self.rng.normal(0.0, 0.05), 0.01, 0.97)
        )

        return telemetry, SyntheticRunState(fail_prob=fail_prob, rerun_pass_prob=rerun_pass_prob, transient_score=transient_score)

    def _baseline_value(self, metric: str, load_level: float, noise: float) -> float:
        if metric == "lock_wait_ratio":
            return 0.03 + 0.05 * load_level + 0.01 * noise
        if metric == "txn_retry_rate":
            return 0.02 + 0.04 * load_level + 0.01 * noise
        if metric == "deadlock_count":
            return max(0.0, 0.2 + 0.4 * load_level + 0.15 * noise)
        if metric == "raft_leader_changes":
            return max(0.0, 0.5 + 0.3 * load_level + 0.1 * noise)
        if metric == "raft_proposal_latency_p95_ms":
            return 6.0 + 6.0 * load_level + noise
        if metric == "raft_apply_latency_p95_ms":
            return 5.5 + 5.0 * load_level + noise
        if metric == "lsm_compaction_pending_mb":
            return 40.0 + 30.0 * load_level + 5.0 * noise
        if metric == "lsm_write_stall_count":
            return max(0.0, 0.7 + 0.9 * load_level + 0.2 * noise)
        if metric == "lsm_flush_duration_p95_ms":
            return 8.0 + 6.0 * load_level + noise
        if metric == "cpu_usage_pct":
            return 35.0 + 25.0 * load_level + 3.0 * noise
        if metric == "io_wait_pct":
            return 3.0 + 7.0 * load_level + noise
        if metric == "disk_latency_p95_ms":
            return 2.5 + 4.0 * load_level + 0.8 * noise
        if metric == "network_rtt_p95_ms":
            return 0.9 + 2.8 * load_level + 0.5 * noise
        if metric == "queue_wait_ms":
            return 120.0 + 180.0 * load_level + 40.0 * noise
        return max(0.0, 1.0 + noise)
