from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from state_triage.evaluation.evaluator import BinaryEvaluator
from state_triage.evaluation.splits import generate_splits
from state_triage.models.backends import SklearnModelBackend
from state_triage.utils.io import dump_json, load_yaml, read_table, write_table
from state_triage.utils.paths import ARTIFACTS_DIR, CONF_DIR, ensure_project_dirs



def run_train(
    experiment_conf: Path | None = None,
    model_conf: Path | None = None,
) -> dict[str, Any]:
    ensure_project_dirs()
    warnings.filterwarnings(
        "ignore",
        message=r"`sklearn\.utils\.parallel\.delayed` should be used",
        category=UserWarning,
    )

    exp_conf = load_yaml(experiment_conf or CONF_DIR / "experiments.yaml")
    models_conf = load_yaml(model_conf or CONF_DIR / "models.yaml")

    threshold = float(exp_conf["model"]["decision_threshold"])
    seeds = list(exp_conf["model"]["train_seeds"])

    features_df = read_table(ARTIFACTS_DIR / "features.parquet")
    feature_cols = [c for c in features_df.columns if c.startswith("f_")]

    evaluator = BinaryEvaluator(fixed_fpr=float(exp_conf["model"]["fixed_fpr"]))
    splits = generate_splits(features_df, seeds=seeds)

    model_defs = {
        name: conf for name, conf in models_conf["models"].items() if bool(conf.get("enabled", True))
    }

    metrics_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    for split in splits:
        train_df = features_df.loc[split.train_ids]
        test_df = features_df.loc[split.test_ids]

        x_train = train_df[feature_cols]
        y_train = train_df["flaky_label"].astype(int)
        x_test = test_df[feature_cols]
        y_test = test_df["flaky_label"].astype(int)

        for model_name, conf in model_defs.items():
            backend = SklearnModelBackend(model_name=model_name, params=dict(conf.get("params", {})))
            backend.fit((x_train, y_train))

            t0 = time.perf_counter()
            y_prob = backend.predict_proba(x_test)
            batch_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            y_pred = (y_prob >= threshold).astype(int)

            perf = evaluator.compute_metrics(y_true=y_test, y_pred=y_pred, y_prob=y_prob)
            p50_ms, p95_ms = _measure_latency_ms(backend, x_test)

            metrics_rows.append(
                {
                    "model": model_name,
                    "split_type": split.split_type.value,
                    "split_name": split.split_name,
                    "seed": split.seed,
                    **perf,
                    "p50_latency_ms": p50_ms,
                    "p95_latency_ms": p95_ms,
                    "batch_latency_ms": float(batch_elapsed_ms),
                    "cpu_proxy_pct": float(_cpu_proxy(model_name, len(feature_cols), p95_ms)),
                    "n_test": int(len(x_test)),
                }
            )

            for idx in x_test.index.to_list():
                pred_rows.append(
                    {
                        "run_id": features_df.loc[idx, "run_id"],
                        "model": model_name,
                        "split_type": split.split_type.value,
                        "split_name": split.split_name,
                        "seed": split.seed,
                        "y_true": int(features_df.loc[idx, "flaky_label"]),
                        "y_prob": float(y_prob.loc[idx]),
                        "y_pred": int(y_pred.loc[idx]),
                        "workload_type": features_df.loc[idx, "workload_type"],
                        "db_version": features_df.loc[idx, "db_version"],
                    }
                )

    metrics_df = pd.DataFrame(metrics_rows)
    preds_df = pd.DataFrame(pred_rows)

    write_table(metrics_df, ARTIFACTS_DIR / "metrics_per_split.csv")
    write_table(preds_df, ARTIFACTS_DIR / "predictions" / "all_predictions.parquet")

    summary = _summary(metrics_df)
    dump_json(ARTIFACTS_DIR / "train_summary.json", summary)

    best_model = summary["best_model_by_random_pr_auc"]
    final_backend = SklearnModelBackend(
        model_name=best_model,
        params=dict(model_defs[best_model].get("params", {})),
    )
    x_all = features_df[feature_cols]
    y_all = features_df["flaky_label"].astype(int)
    final_backend.fit((x_all, y_all))
    final_backend.save(str(ARTIFACTS_DIR / "models" / "best_model.joblib"))

    full_prob = final_backend.predict_proba(x_all)
    full_scores = pd.DataFrame(
        {
            "run_id": features_df["run_id"],
            "flaky_label": y_all,
            "workload_type": features_df["workload_type"],
            "db_version": features_df["db_version"],
            "y_prob": full_prob,
            "y_pred": (full_prob >= threshold).astype(int),
            "model": best_model,
        }
    )
    write_table(full_scores, ARTIFACTS_DIR / "predictions" / "full_scores.parquet")

    return summary



def _measure_latency_ms(
    model: SklearnModelBackend,
    x_test: pd.DataFrame,
    sample_size: int = 256,
    repeats: int = 20,
) -> tuple[float, float]:
    if x_test.empty:
        return 0.0, 0.0

    if len(x_test) > sample_size:
        sample = x_test.sample(sample_size, random_state=42)
    else:
        sample = x_test

    latencies = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = model.predict_proba(sample)
        per_inference_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(sample))
        latencies.append(per_inference_ms)

    return float(np.percentile(latencies, 50)), float(np.percentile(latencies, 95))



def _cpu_proxy(model_name: str, feature_count: int, p95_ms: float) -> float:
    model_factor = {
        "logistic_regression": 8.0,
        "random_forest": 16.0,
        "lightgbm": 14.0,
    }.get(model_name, 12.0)
    value = model_factor + 0.22 * feature_count + 2.5 * p95_ms
    return float(min(95.0, max(1.0, value)))



def _summary(metrics_df: pd.DataFrame) -> dict[str, Any]:
    if metrics_df.empty:
        raise RuntimeError("No metrics produced")

    random_only = metrics_df[metrics_df["split_type"] == "random"]
    random_rank = random_only.groupby("model")["pr_auc"].mean().sort_values(ascending=False)
    best_model = str(random_rank.index[0])

    agg = (
        metrics_df.groupby(["model", "split_type"])[["auc", "pr_auc", "f1", "mcc", "p95_latency_ms", "cpu_proxy_pct"]]
        .mean()
        .round(6)
    )

    return {
        "best_model_by_random_pr_auc": best_model,
        "random_ranking": random_rank.round(6).to_dict(),
        "aggregated_metrics": {
            f"{m}|{s}": values for (m, s), values in agg.to_dict(orient="index").items()
        },
        "rows": int(len(metrics_df)),
    }
