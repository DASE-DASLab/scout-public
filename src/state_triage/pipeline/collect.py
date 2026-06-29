from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from state_triage.collectors.synthetic_collector import SyntheticTelemetryCollector
from state_triage.injectors.synthetic_fault_injector import SyntheticFaultInjector, new_fault_event
from state_triage.utils.io import dump_json, hash_payload, load_yaml, write_table
from state_triage.utils.meta import current_git_commit, now_utc_iso
from state_triage.utils.paths import ARTIFACTS_DIR, CONF_DIR, ensure_project_dirs


def run_collect(experiment_conf: Path | None = None, feature_conf: Path | None = None) -> dict[str, Any]:
    ensure_project_dirs()

    exp_conf = load_yaml(experiment_conf or CONF_DIR / "experiments.yaml")
    feat_conf = load_yaml(feature_conf or CONF_DIR / "features.yaml")

    seed = int(exp_conf["project"]["random_seed"])
    rng = np.random.default_rng(seed)

    collect_conf = exp_conf["collect"]
    label_conf = exp_conf["label"]
    total_runs = int(collect_conf["total_runs"])

    workloads_catalog = _build_workload_catalog(collect_conf["workloads"])
    workload_names = list(workloads_catalog)
    workload_prob = np.array([collect_conf["workloads"][w]["ratio"] for w in workload_names], dtype=float)
    workload_prob = workload_prob / workload_prob.sum()

    collector = SyntheticTelemetryCollector(
        seed=seed,
        nodes=collect_conf["nodes"],
        metric_names=feat_conf["metrics"],
    )
    injector = SyntheticFaultInjector(seed=seed + 1, fault_weights=collect_conf["fault_weights"])

    start_time = datetime.fromisoformat(collect_conf["start_time_utc"]).astimezone(UTC)
    interval_seconds = int(collect_conf["interval_seconds"])

    runs_rows: list[dict[str, Any]] = []
    telemetry_rows: list[pd.DataFrame] = []
    fault_rows: list[dict[str, Any]] = []
    truth_rows: list[dict[str, Any]] = []

    for i in range(total_runs):
        run_id = f"run_{i:07d}"
        workload = str(rng.choice(workload_names, p=workload_prob))
        test_id = str(rng.choice(workloads_catalog[workload]))
        db_version = str(rng.choice(collect_conf["db_versions"]))
        commit_id = str(rng.choice(collect_conf["commit_ids"]))

        base_ts = start_time + timedelta(seconds=i * interval_seconds)
        event = new_fault_event(run_id=run_id, idx=i, start_time_utc=base_ts)
        fault = injector.apply(event)
        fault_rows.append(
            {
                **fault,
                "params_json": json.dumps(fault["params_json"], ensure_ascii=False, sort_keys=True),
            }
        )

        fault_effect = _fault_effect(fault)
        workload_factor = float(collect_conf["workloads"][workload]["workload_factor"])
        telemetry_df, run_state = collector.generate_run(
            run_id=run_id,
            start_time_utc=base_ts,
            workload_factor=workload_factor,
            fault_effect=fault_effect,
        )
        telemetry_rows.append(telemetry_df)

        fail_draw = float(rng.random())
        status = "fail" if fail_draw < run_state.fail_prob else "pass"
        if status == "fail" and fault["severity_level"] >= 3 and rng.random() < 0.07:
            status = "timeout"

        duration_ms = _duration_ms(workload, fault, rng)
        end_ts = base_ts + timedelta(milliseconds=duration_ms)

        runs_rows.append(
            {
                "run_id": run_id,
                "test_id": test_id,
                "commit_id": commit_id,
                "db_version": db_version,
                "workload_type": workload,
                "start_time_utc": base_ts,
                "end_time_utc": end_ts,
                "status": status,
                "is_rerun": False,
                "parent_run_id": None,
            }
        )

        truth_rows.append(
            {
                "run_id": run_id,
                "rerun_pass_prob": run_state.rerun_pass_prob,
                "transient_score": run_state.transient_score,
                "fail_prob": run_state.fail_prob,
                "fault_type": fault["fault_type"],
                "fault_severity": fault["severity_level"],
            }
        )

    runs_df = pd.DataFrame(runs_rows)
    telemetry_df = pd.concat(telemetry_rows, ignore_index=True)
    fault_df = pd.DataFrame(fault_rows)
    truth_df = pd.DataFrame(truth_rows)

    write_table(runs_df, ARTIFACTS_DIR / "runs.parquet")
    write_table(telemetry_df, ARTIFACTS_DIR / "telemetry.parquet")
    write_table(fault_df, ARTIFACTS_DIR / "fault_events.parquet")
    write_table(truth_df, ARTIFACTS_DIR / "sim_truth.parquet")

    dump_json(ARTIFACTS_DIR / "workloads" / "catalog.json", workloads_catalog)

    metadata = {
        "generated_at_utc": now_utc_iso(),
        "git_commit": current_git_commit(),
        "config_hash": hash_payload({"experiments": exp_conf, "features": feat_conf}),
        "random_seed": seed,
        "rows": {
            "runs": int(len(runs_df)),
            "telemetry": int(len(telemetry_df)),
            "fault_events": int(len(fault_df)),
        },
        "label_defaults": {
            "rerun_count": int(label_conf["rerun_count"]),
            "shadow_pass_sample_ratio": float(label_conf["shadow_pass_sample_ratio"]),
        },
    }
    dump_json(ARTIFACTS_DIR / "collect_metadata.json", metadata)
    return metadata



def _build_workload_catalog(workloads_conf: dict[str, Any]) -> dict[str, list[str]]:
    catalog: dict[str, list[str]] = {}
    for workload, conf in workloads_conf.items():
        count_tests = int(conf["count_tests"])
        catalog[workload] = [f"{workload}_test_{idx:03d}" for idx in range(1, count_tests + 1)]
    return catalog



def _fault_effect(fault_record: dict[str, Any]) -> dict[str, float]:
    severity = float(fault_record["severity_level"])
    fault_type = str(fault_record["fault_type"])

    effect = {
        "global_severity": severity,
        "lock_wait_ratio": 0.01 * severity,
        "txn_retry_rate": 0.01 * severity,
        "deadlock_count": 0.2 * severity,
        "raft_leader_changes": 0.4 * severity,
        "raft_proposal_latency_p95_ms": 1.8 * severity,
        "raft_apply_latency_p95_ms": 1.6 * severity,
        "lsm_compaction_pending_mb": 3.0 * severity,
        "lsm_write_stall_count": 0.4 * severity,
        "lsm_flush_duration_p95_ms": 1.5 * severity,
        "cpu_usage_pct": 2.5 * severity,
        "io_wait_pct": 0.8 * severity,
        "disk_latency_p95_ms": 0.9 * severity,
        "network_rtt_p95_ms": 0.5 * severity,
        "queue_wait_ms": 30.0 * severity,
    }

    if fault_type == "network_delay":
        effect["network_rtt_p95_ms"] += 4.0 * severity
        effect["raft_proposal_latency_p95_ms"] += 1.5 * severity
    elif fault_type == "packet_loss":
        effect["txn_retry_rate"] += 0.03 * severity
        effect["network_rtt_p95_ms"] += 2.2 * severity
    elif fault_type == "cpu_pressure":
        effect["cpu_usage_pct"] += 9.0 * severity
        effect["io_wait_pct"] += 1.2 * severity
    elif fault_type == "disk_io_noise":
        effect["disk_latency_p95_ms"] += 4.0 * severity
        effect["lsm_flush_duration_p95_ms"] += 2.8 * severity
    elif fault_type == "leader_change":
        effect["raft_leader_changes"] += 1.7 * severity
        effect["raft_apply_latency_p95_ms"] += 2.5 * severity
    return effect



def _duration_ms(workload: str, fault: dict[str, Any], rng: np.random.Generator) -> int:
    base = {
        "read_heavy": 240,
        "write_heavy": 340,
        "mixed": 300,
    }[workload]
    penalty = int(35 * int(fault["severity_level"]))
    jitter = int(rng.normal(0, 40))
    return max(80, base + penalty + jitter)
