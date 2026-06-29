from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

from state_triage.evaluation.evaluator import BinaryEvaluator
from state_triage.models.backends import SklearnModelBackend
from state_triage.online.replay import OnlineReplaySimulator, ReplayConfig
from state_triage.utils.io import dump_json, load_yaml, read_table, write_table
from state_triage.utils.paths import ARTIFACTS_DIR, CONF_DIR, ensure_project_dirs



def run_eval(
    experiment_conf: Path | None = None,
    model_conf: Path | None = None,
) -> dict[str, Any]:
    ensure_project_dirs()
    exp_conf = load_yaml(experiment_conf or CONF_DIR / "experiments.yaml")
    _ = load_yaml(model_conf or CONF_DIR / "models.yaml")

    metrics_df = read_table(ARTIFACTS_DIR / "metrics_per_split.csv")
    preds_df = read_table(ARTIFACTS_DIR / "predictions" / "all_predictions.parquet")
    full_scores = read_table(ARTIFACTS_DIR / "predictions" / "full_scores.parquet")

    stats_df = _build_stat_tests(metrics_df)
    write_table(stats_df, ARTIFACTS_DIR / "stats_tests.csv")

    thresholds = list(exp_conf["model"]["online"]["threshold_grid"])
    online_reports = []
    for th in thresholds:
        simulator = OnlineReplaySimulator(ReplayConfig(threshold=float(th)))
        online_reports.append(simulator.run(full_scores))

    online_summary = {
        "best_by_queue_saved": sorted(online_reports, key=lambda x: x["queue_wait_saved_ms"], reverse=True)[0],
        "all": online_reports,
    }
    dump_json(ARTIFACTS_DIR / "online_simulation_report.json", online_summary)

    explain_summary = _run_explainability(full_scores)

    eval_summary = {
        "stats_rows": int(len(stats_df)),
        "online_candidates": len(online_reports),
        "best_online_threshold": float(online_summary["best_by_queue_saved"]["threshold"]),
        "explainability": explain_summary,
        "prediction_rows": int(len(preds_df)),
    }
    dump_json(ARTIFACTS_DIR / "eval_summary.json", eval_summary)
    return eval_summary



def _build_stat_tests(metrics_df: pd.DataFrame) -> pd.DataFrame:
    evaluator = BinaryEvaluator()
    result_rows: list[dict[str, Any]] = []

    random_df = metrics_df[metrics_df["split_type"] == "random"]
    model_order = random_df.groupby("model")["pr_auc"].mean().sort_values(ascending=False).index.to_list()
    if not model_order:
        return pd.DataFrame(columns=["metric", "model_a", "model_b", "p_value", "effect_size", "ci_low", "ci_high"])
    best = model_order[0]

    for metric in ["pr_auc", "auc", "f1", "mcc"]:
        base = random_df[random_df["model"] == best].sort_values("seed")
        for model in model_order[1:]:
            comp = random_df[random_df["model"] == model].sort_values("seed")
            merged = base[["seed", metric]].merge(comp[["seed", metric]], on="seed", suffixes=("_a", "_b"))
            if merged.empty:
                continue
            test_res = evaluator.stat_test(merged[f"{metric}_a"], merged[f"{metric}_b"])
            result_rows.append(
                {
                    "metric": metric,
                    "model_a": best,
                    "model_b": model,
                    **test_res,
                }
            )

    return pd.DataFrame(result_rows)



def _run_explainability(full_scores: pd.DataFrame) -> dict[str, Any]:
    features_df = read_table(ARTIFACTS_DIR / "features.parquet")
    telemetry_df = read_table(ARTIFACTS_DIR / "telemetry.parquet")
    backend = SklearnModelBackend.load(str(ARTIFACTS_DIR / "models" / "best_model.joblib"))

    feature_cols = [c for c in features_df.columns if c.startswith("f_")]
    x = features_df[feature_cols]

    sample_x = x.sample(min(len(x), 1800), random_state=42)
    explain_batch = None
    if hasattr(backend.model, "named_steps") and "standardscaler" in backend.model.named_steps:
        scaler = backend.model.named_steps["standardscaler"]
        if "logisticregression" in backend.model.named_steps:
            estimator = backend.model.named_steps["logisticregression"]
            transformed = pd.DataFrame(
                scaler.transform(sample_x),
                columns=sample_x.columns,
                index=sample_x.index,
            )
            explainer = shap.LinearExplainer(estimator, transformed)
            shap_values = explainer(transformed)

            def explain_batch(df: pd.DataFrame) -> shap.Explanation:
                transformed_df = pd.DataFrame(
                    scaler.transform(df),
                    columns=df.columns,
                    index=df.index,
                )
                return explainer(transformed_df)
        else:
            explainer = shap.Explainer(backend.model, sample_x)
            shap_values = explainer(sample_x)

            def explain_batch(df: pd.DataFrame) -> shap.Explanation:
                return explainer(df)
    else:
        explainer = shap.Explainer(backend.model, sample_x)
        shap_values = explainer(sample_x)

        def explain_batch(df: pd.DataFrame) -> shap.Explanation:
            return explainer(df)

    values = shap_values.values
    if values.ndim == 3:
        values = values[:, :, 1]

    mean_abs = np.abs(values).mean(axis=0)
    global_df = pd.DataFrame({"feature": sample_x.columns, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False
    )
    write_table(global_df, ARTIFACTS_DIR / "explainability" / "shap_global.csv")

    joined = full_scores.merge(features_df[["run_id"] + feature_cols], on="run_id", how="inner")
    tp = joined[(joined["flaky_label"] == 1) & (joined["y_pred"] == 1)]
    fp = joined[(joined["flaky_label"] == 0) & (joined["y_pred"] == 1)]
    fn = joined[(joined["flaky_label"] == 1) & (joined["y_pred"] == 0)]

    case_map = {
        "true_positive": tp.head(1),
        "false_positive": fp.head(1),
        "false_negative": fn.head(1),
    }

    case_files = []
    case_csv_files = []
    for case_name, case_df in case_map.items():
        if case_df.empty:
            continue
        case = case_df.iloc[0]
        case_features = case[feature_cols].to_frame().T

        c_val = explain_batch(case_features)
        c_values = c_val.values
        if c_values.ndim == 3:
            c_values = c_values[:, :, 1]

        contrib = pd.Series(c_values[0], index=feature_cols).abs().sort_values(ascending=False).head(8)
        telemetry_sample = telemetry_df[telemetry_df["run_id"] == case["run_id"]].head(12)

        md = [
            f"# {case_name}",
            "",
            f"- run_id: {case['run_id']}",
            f"- y_true: {int(case['flaky_label'])}",
            f"- y_pred: {int(case['y_pred'])}",
            f"- y_prob: {float(case['y_prob']):.4f}",
            "",
            "## Top Feature Contributions",
        ]
        for feat, val in contrib.items():
            md.append(f"- {feat}: {float(val):.6f}")

        md.append("")
        md.append("## Telemetry Evidence (sample)")
        md.append("")
        for _, trow in telemetry_sample.iterrows():
            md.append(
                f"- {trow['ts_utc']} | {trow['node_id']} | {trow['metric_name']}={float(trow['metric_value']):.5f}"
            )

        case_path = ARTIFACTS_DIR / "explainability" / "cases" / f"{case_name}.md"
        case_path.write_text("\n".join(md), encoding="utf-8")
        contrib_df = pd.DataFrame(
            {
                "feature": contrib.index.tolist(),
                "abs_shap": contrib.to_numpy(dtype=float),
                "run_id": [case["run_id"]] * len(contrib),
                "case_type": [case_name] * len(contrib),
            }
        )
        csv_path = ARTIFACTS_DIR / "explainability" / "cases" / f"{case_name}.csv"
        write_table(contrib_df, csv_path)
        case_files.append(str(case_path))
        case_csv_files.append(str(csv_path))

    return {
        "global_top_features": global_df.head(20)["feature"].tolist(),
        "cases": case_files,
        "case_contrib_csv": case_csv_files,
    }
