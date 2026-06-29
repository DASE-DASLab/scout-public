from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from state_triage.domain.enums import FaultType, RunStatus, WorkloadType


@dataclass(slots=True)
class RunRecord:
    run_id: str
    test_id: str
    commit_id: str
    db_version: str
    workload_type: WorkloadType
    start_time_utc: datetime
    end_time_utc: datetime
    status: RunStatus
    is_rerun: bool
    parent_run_id: str | None


@dataclass(slots=True)
class FaultEventRecord:
    event_id: str
    run_id: str
    fault_type: FaultType
    severity_level: int
    start_time_utc: datetime
    end_time_utc: datetime
    params_json: str


@dataclass(slots=True)
class LabelRecord:
    run_id: str
    flaky_label: int
    label_status: str
    rerun_count: int
    label_rule_version: str


@dataclass(slots=True)
class ExperimentMeta:
    random_seed: int
    git_commit: str
    config_hash: str
    extra: dict[str, Any]
