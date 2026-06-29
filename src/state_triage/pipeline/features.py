from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from state_triage.features.state_feature_extractor import StateFeatureExtractor
from state_triage.utils.io import dump_json, load_yaml, read_table, write_table
from state_triage.utils.paths import ARTIFACTS_DIR, CONF_DIR, ensure_project_dirs


KEY_FIELDS = ["run_id", "feature_vector_version", "workload_type", "db_version", "test_id"]



def run_features(
    experiment_conf: Path | None = None,
    feature_conf: Path | None = None,
) -> dict[str, Any]:
    ensure_project_dirs()
    exp_conf = load_yaml(experiment_conf or CONF_DIR / "experiments.yaml")
    feat_conf = load_yaml(feature_conf or CONF_DIR / "features.yaml")

    missing_fill = float(exp_conf["features"].get("missing_fill_value", 0.0))
    window_start = int(feat_conf["window"]["start_sec"])
    window_end = int(feat_conf["window"]["end_sec"])

    runs_df = read_table(ARTIFACTS_DIR / "runs.parquet")
    labels_df = read_table(ARTIFACTS_DIR / "labels.parquet")
    telemetry_df = read_table(ARTIFACTS_DIR / "telemetry.parquet")

    valid_labels = labels_df[labels_df["label_status"] == "valid"].copy()
    target_runs = (
        runs_df.merge(valid_labels[["run_id", "flaky_label"]], on="run_id", how="inner")
        .assign(start_time_utc=lambda df: pd.to_datetime(df["start_time_utc"]))
        .sort_values("start_time_utc")
        .reset_index(drop=True)
    )

    # Strict-causal context: for a run i, history features depend only on earlier primary runs
    # of the same test_id (no lookahead leakage).
    primary_runs = runs_df[runs_df["is_rerun"] == False].copy()  # noqa: E712
    primary_runs["start_time_utc"] = pd.to_datetime(primary_runs["start_time_utc"])
    primary_runs["end_time_utc"] = pd.to_datetime(primary_runs["end_time_utc"])
    primary_runs["duration_ms"] = (primary_runs["end_time_utc"] - primary_runs["start_time_utc"]).dt.total_seconds() * 1000.0
    primary_runs["is_fail"] = primary_runs["status"].isin(["fail", "timeout", "error"]).astype(int)
    primary_runs = primary_runs.sort_values("start_time_utc").reset_index(drop=True)

    context_map: dict[str, dict[str, float]] = {}
    state_by_test: dict[str, dict[str, Any]] = {}
    for _, r in primary_runs.iterrows():
        test_id = str(r["test_id"])
        st = state_by_test.get(test_id)
        if st is None:
            st = {"durations": [], "fail_sum": 0, "total": 0}
            state_by_test[test_id] = st

        prev_durations: list[float] = st["durations"]
        fail_sum = int(st["fail_sum"])
        total = int(st["total"])
        context_map[str(r["run_id"])] = {
            "test_duration_baseline_ms": float(np.median(prev_durations)) if prev_durations else 0.0,
            "historical_failure_rate": float(fail_sum / total) if total > 0 else 0.0,
        }

        prev_durations.append(float(r["duration_ms"]))
        st["fail_sum"] = fail_sum + int(r["is_fail"])
        st["total"] = total + 1

    extractor = StateFeatureExtractor(aggregations=tuple(feat_conf.get("aggregations", ["mean", "max", "std", "p95"])))

    telemetry_groups = {k: df for k, df in telemetry_df.groupby("run_id")}

    feature_rows: list[dict[str, Any]] = []
    for _, row in target_runs.iterrows():
        run_id = str(row["run_id"])
        run_start = pd.to_datetime(row["start_time_utc"])
        t_start = run_start + timedelta(seconds=window_start)
        t_end = run_start + timedelta(seconds=window_end)

        tdf = telemetry_groups.get(run_id, pd.DataFrame(columns=telemetry_df.columns))
        if not tdf.empty:
            tdf = tdf[(pd.to_datetime(tdf["ts_utc"]) >= t_start) & (pd.to_datetime(tdf["ts_utc"]) <= t_end)]

        ctx = context_map.get(run_id, {"test_duration_baseline_ms": 0.0, "historical_failure_rate": 0.0})
        context = {
            "feature_vector_version": feat_conf.get("feature_vector_version", "v1"),
            "test_duration_baseline_ms": float(ctx["test_duration_baseline_ms"]),
            "historical_failure_rate": float(ctx["historical_failure_rate"]),
            "queue_wait_ms": float(_median_metric(tdf, "queue_wait_ms")),
            "workload_type": str(row["workload_type"]),
        }

        f_row = extractor.extract(run_id=run_id, telemetry_slice=tdf, context=context)
        f_row["workload_type"] = str(row["workload_type"])
        f_row["db_version"] = str(row["db_version"])
        f_row["test_id"] = str(row["test_id"])
        f_row["flaky_label"] = int(row["flaky_label"])
        feature_rows.append(f_row)

    features_df = pd.DataFrame(feature_rows)
    if features_df.empty:
        raise RuntimeError("No features generated; check labels or telemetry inputs")

    numeric_cols = [c for c in features_df.columns if c.startswith("f_")]
    features_df[numeric_cols] = features_df[numeric_cols].fillna(missing_fill)

    write_table(features_df, ARTIFACTS_DIR / "features.parquet")
    audit = _feature_audit(features_df)
    dump_json(ARTIFACTS_DIR / "feature_audit.json", audit)
    return audit



def _median_metric(df: pd.DataFrame, metric: str) -> float:
    if df.empty:
        return 0.0
    sub = df[df["metric_name"] == metric]["metric_value"]
    if sub.empty:
        return 0.0
    return float(sub.median())



def _feature_audit(features_df: pd.DataFrame) -> dict[str, Any]:
    leak_patterns = ["label", "rerun", "shadow", "parent"]
    leakage_cols = [c for c in features_df.columns if any(p in c.lower() for p in leak_patterns) and c != "flaky_label"]

    constant_cols = []
    missing_ratio = {}
    for col in features_df.columns:
        missing_ratio[col] = float(features_df[col].isna().mean())
        if features_df[col].nunique(dropna=False) <= 1:
            constant_cols.append(col)

    key_missing_ratio = {k: missing_ratio.get(k, 1.0) for k in KEY_FIELDS}
    audit = {
        "rows": int(len(features_df)),
        "cols": int(features_df.shape[1]),
        "leakage_columns": leakage_cols,
        "constant_columns": constant_cols,
        "missing_ratio": missing_ratio,
        "key_missing_ratio": key_missing_ratio,
        "passed": len(leakage_cols) == 0 and max(key_missing_ratio.values()) <= 0.01,
    }
    return audit
