from datetime import UTC, datetime

import pandas as pd

from state_triage.features.state_feature_extractor import StateFeatureExtractor


def test_extract_includes_required_context_features() -> None:
    extractor = StateFeatureExtractor()
    telemetry = pd.DataFrame(
        {
            "run_id": ["r1", "r1", "r1", "r1"],
            "ts_utc": [datetime.now(UTC)] * 4,
            "metric_name": ["lock_wait_ratio", "lock_wait_ratio", "cpu_usage_pct", "cpu_usage_pct"],
            "metric_value": [0.1, 0.2, 30.0, 40.0],
            "node_id": ["n1", "n2", "n1", "n2"],
        }
    )
    context = {
        "feature_vector_version": "v1",
        "test_duration_baseline_ms": 320.0,
        "historical_failure_rate": 0.21,
        "queue_wait_ms": 90.0,
        "workload_type": "mixed",
    }

    feat = extractor.extract("r1", telemetry, context)

    assert feat["run_id"] == "r1"
    assert "f_lock_wait_ratio_mean" in feat
    assert feat["f_test_duration_baseline_ms"] == 320.0
    assert feat["f_workload_mixed"] == 1.0
