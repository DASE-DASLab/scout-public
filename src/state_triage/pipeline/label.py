from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from state_triage.labeling.rerun_labeler import RerunLabelStrategy
from state_triage.utils.io import dump_json, load_yaml, read_table, write_table
from state_triage.utils.paths import ARTIFACTS_DIR, CONF_DIR, ensure_project_dirs


FAIL_LIKE = {"fail", "timeout", "error"}


def run_label(experiment_conf: Path | None = None) -> dict[str, Any]:
    ensure_project_dirs()
    exp_conf = load_yaml(experiment_conf or CONF_DIR / "experiments.yaml")

    seed = int(exp_conf["project"]["random_seed"]) + 100
    rng = np.random.default_rng(seed)

    label_conf = exp_conf["label"]
    rerun_count = int(label_conf["rerun_count"])
    shadow_ratio = float(label_conf["shadow_pass_sample_ratio"])
    shadow_reruns = int(label_conf["shadow_rerun_count"])
    invalid_rate = float(label_conf.get("invalid_label_rate", 0.0))

    runs_df = read_table(ARTIFACTS_DIR / "runs.parquet")
    truth_df = read_table(ARTIFACTS_DIR / "sim_truth.parquet").set_index("run_id")

    primary_df = runs_df[runs_df["is_rerun"] == False].copy()  # noqa: E712
    fail_df = primary_df[primary_df["status"].isin(FAIL_LIKE)].copy()

    strategy = RerunLabelStrategy(rerun_count=rerun_count)

    rerun_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    shadow_rows: list[dict[str, Any]] = []

    next_idx = int(runs_df["run_id"].str.replace("run_", "", regex=False).astype(int).max()) + 1

    for _, row in fail_df.iterrows():
        run_id = str(row["run_id"])
        rerun_pass_prob = float(truth_df.loc[run_id, "rerun_pass_prob"])

        rerun_results = []
        for _ in range(rerun_count):
            rerun_status = "pass" if rng.random() < rerun_pass_prob else "fail"
            rerun_results.append(rerun_status)

            rerun_rows.append(
                {
                    "run_id": f"run_{next_idx:07d}",
                    "test_id": row["test_id"],
                    "commit_id": row["commit_id"],
                    "db_version": row["db_version"],
                    "workload_type": row["workload_type"],
                    "start_time_utc": row["end_time_utc"],
                    "end_time_utc": row["end_time_utc"],
                    "status": rerun_status,
                    "is_rerun": True,
                    "parent_run_id": run_id,
                }
            )
            next_idx += 1

        label_record = strategy.generate_label(run_id, rerun_results)
        if rng.random() < invalid_rate:
            label_record["flaky_label"] = -1
            label_record["label_status"] = "invalid"
        label_rows.append(label_record)

    pass_df = primary_df[primary_df["status"] == "pass"].copy()
    shadow_count = max(1, int(len(pass_df) * shadow_ratio))
    if shadow_count > len(pass_df):
        shadow_count = len(pass_df)

    for _, row in pass_df.sample(n=shadow_count, random_state=seed).iterrows():
        run_id = str(row["run_id"])
        rerun_pass_prob = float(truth_df.loc[run_id, "rerun_pass_prob"])
        for _ in range(shadow_reruns):
            shadow_rows.append(
                {
                    "run_id": run_id,
                    "shadow_status": "pass" if rng.random() < rerun_pass_prob else "fail",
                }
            )

    labels_df = pd.DataFrame(label_rows)
    reruns_df = pd.DataFrame(rerun_rows)
    if not reruns_df.empty:
        runs_df = pd.concat([runs_df, reruns_df], ignore_index=True)

    write_table(runs_df, ARTIFACTS_DIR / "runs.parquet")
    write_table(labels_df, ARTIFACTS_DIR / "labels.parquet")
    write_table(pd.DataFrame(shadow_rows), ARTIFACTS_DIR / "shadow_reruns.parquet")

    report = {
        "primary_runs": int(len(primary_df)),
        "primary_fail_like_runs": int(len(fail_df)),
        "reruns_generated": int(len(rerun_rows)),
        "labels_total": int(len(labels_df)),
        "labels_valid": int((labels_df["label_status"] == "valid").sum()) if not labels_df.empty else 0,
        "flaky_positive": int((labels_df["flaky_label"] == 1).sum()) if not labels_df.empty else 0,
        "shadow_reruns": int(len(shadow_rows)),
    }
    dump_json(ARTIFACTS_DIR / "label_report.json", report)

    dataset_report = {
        "total_test_runs": int((runs_df["is_rerun"] == False).sum()),  # noqa: E712
        "fail_samples": int(len(fail_df)),
        "flaky_positive": int((labels_df["flaky_label"] == 1).sum()) if not labels_df.empty else 0,
        "workload_distribution": (
            primary_df["workload_type"].value_counts(normalize=True).sort_index().round(4).to_dict()
            if not primary_df.empty
            else {}
        ),
    }
    dump_json(ARTIFACTS_DIR / "dataset_report.json", dataset_report)
    return report
