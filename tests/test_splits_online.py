import pandas as pd

from state_triage.evaluation.splits import generate_splits
from state_triage.online.replay import OnlineReplaySimulator, ReplayConfig


def test_generate_splits_contains_three_split_types() -> None:
    df = pd.DataFrame(
        {
            "run_id": [f"r{i}" for i in range(30)],
            "flaky_label": [i % 2 for i in range(30)],
            "workload_type": ["read_heavy"] * 10 + ["write_heavy"] * 10 + ["mixed"] * 10,
            "db_version": ["v1"] * 15 + ["v2"] * 15,
        }
    )
    splits = generate_splits(df, seeds=[1, 2])
    split_types = {s.split_type.value for s in splits}
    assert {"random", "cross_workload", "cross_version"}.issubset(split_types)


def test_online_replay_outputs_expected_fields() -> None:
    df = pd.DataFrame(
        {
            "run_id": ["a", "b", "c", "d"],
            "flaky_label": [1, 0, 1, 0],
            "y_prob": [0.9, 0.8, 0.2, 0.1],
        }
    )
    sim = OnlineReplaySimulator(ReplayConfig(threshold=0.5))
    out = sim.run(df)
    assert set(out) >= {
        "threshold",
        "total_cases",
        "manual_investigations_reduced",
        "extra_reruns",
        "queue_wait_saved_ms",
        "action_distribution",
    }
