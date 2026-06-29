from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from state_triage.integrations.github.dataset import (
    AttemptProxyLabelSpec,
    EpisodeLabelSpec,
    add_strict_causal_history_features,
    build_attempt_proxy_episodes,
    build_failure_episodes,
    build_sparse_metadata_text,
    runs_to_dataframe,
)


def _run(
    *,
    run_id: int,
    workflow_id: int,
    name: str,
    sha: str,
    created_at: datetime,
    conclusion: str,
    status: str = "completed",
    head_branch: str = "master",
    event: str = "push",
    path: str = ".github/workflows/ci.yml",
    run_attempt: int = 1,
) -> dict:
    return {
        "id": run_id,
        "workflow_id": workflow_id,
        "name": name,
        "head_sha": sha,
        "head_branch": head_branch,
        "event": event,
        "path": path,
        "status": status,
        "conclusion": conclusion,
        "created_at": created_at.isoformat().replace("+00:00", "Z"),
        "run_started_at": (created_at + timedelta(minutes=1)).isoformat().replace("+00:00", "Z"),
        "updated_at": (created_at + timedelta(minutes=3)).isoformat().replace("+00:00", "Z"),
        "run_attempt": int(run_attempt),
        "run_number": run_id,
        "actor": {"type": "User", "login": "someone"},
    }


def test_build_failure_episodes_labels_and_censoring() -> None:
    t0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
    repo = "org/repo"

    runs = [
        # Group A: fail then pass within horizon -> flaky_label=1
        _run(run_id=1, workflow_id=10, name="CI", sha="aaa", created_at=t0, conclusion="failure"),
        _run(run_id=2, workflow_id=10, name="CI", sha="aaa", created_at=t0 + timedelta(minutes=10), conclusion="success"),
        # Group B: fail then fail -> flaky_label=0
        _run(run_id=3, workflow_id=10, name="CI", sha="bbb", created_at=t0 + timedelta(hours=1), conclusion="failure"),
        _run(run_id=4, workflow_id=10, name="CI", sha="bbb", created_at=t0 + timedelta(hours=1, minutes=8), conclusion="failure"),
        # Group C: fail with no rerun -> censored
        _run(run_id=5, workflow_id=10, name="CI", sha="ccc", created_at=t0 + timedelta(hours=2), conclusion="failure"),
        # Group D: rerun outside horizon -> censored
        _run(run_id=6, workflow_id=11, name="Nightly", sha="ddd", created_at=t0, conclusion="failure"),
        _run(run_id=7, workflow_id=11, name="Nightly", sha="ddd", created_at=t0 + timedelta(hours=30), conclusion="success"),
    ]

    runs_df = runs_to_dataframe(runs, repo_full_name=repo)
    episodes = build_failure_episodes(runs_df, label_spec=EpisodeLabelSpec(max_reruns=3, horizon_hours=24.0))
    assert len(episodes) == 4

    by_sha = {r["head_sha"]: r for r in episodes.to_dict(orient="records")}
    assert by_sha["aaa"]["label_status"] == "valid" and by_sha["aaa"]["flaky_label"] == 1
    assert by_sha["bbb"]["label_status"] == "valid" and by_sha["bbb"]["flaky_label"] == 0
    assert by_sha["ccc"]["label_status"] == "censored"
    assert by_sha["ddd"]["label_status"] == "censored"
    # Duration features are derived only from timestamps and should be present.
    assert abs(float(by_sha["aaa"]["primary_duration_s"]) - 120.0) < 1e-6
    assert isinstance(by_sha["aaa"]["rerun_durations_s"], list) and len(by_sha["aaa"]["rerun_durations_s"]) == 1
    assert abs(float(by_sha["aaa"]["rerun_durations_s"][0]) - 120.0) < 1e-6


def test_sparse_metadata_text_excludes_sha_and_is_normalized() -> None:
    episodes = pd.DataFrame(
        [
            {
                "repo": "PingCAP/TiDB",
                "workflow_name": "BR & Lightning",
                "event": "workflow_dispatch",
                "head_branch": "release-8.5",
                "workflow_path": ".github/workflows/BR.yml",
            }
        ]
    )
    text = build_sparse_metadata_text(episodes).iloc[0]
    assert "sha" not in text
    assert "repo_pingcap_tidb" in text
    assert "workflow_br_lightning" in text
    assert "event_workflow_dispatch" in text
    # '.' is normalized to '_' for safety.
    assert "branch_release-8_5" in text
    assert "path_github_workflows_br_yml" in text


def test_strict_causal_history_features_no_lookahead() -> None:
    t0 = pd.Timestamp("2026-03-01T00:00:00Z")
    episodes = pd.DataFrame(
        [
            {"repo": "r", "workflow_id": 1, "created_at": t0, "label_status": "valid", "flaky_label": 1, "rerun_count": 1},
            {"repo": "r", "workflow_id": 1, "created_at": t0 + pd.Timedelta(hours=1), "label_status": "valid", "flaky_label": 0, "rerun_count": 2},
            {"repo": "r", "workflow_id": 1, "created_at": t0 + pd.Timedelta(hours=2), "label_status": "censored", "flaky_label": 0, "rerun_count": 0},
        ]
    )
    out = add_strict_causal_history_features(episodes)
    assert out.loc[0, "hist_prev_failures"] == 0.0
    assert out.loc[1, "hist_prev_failures"] == 1.0
    # At row1, only row0 is in history: labeled=1, flaky_sum=1 -> rate=1.0
    assert out.loc[1, "hist_prev_labeled"] == 1.0
    assert out.loc[1, "hist_prev_flaky_rate"] == 1.0
    # Row2 is censored; it still sees history from first two rows.
    assert out.loc[2, "hist_prev_failures"] == 2.0
    assert out.loc[2, "hist_prev_labeled"] == 2.0
    assert abs(out.loc[2, "hist_prev_flaky_rate"] - 0.5) < 1e-9


def test_attempt_proxy_episodes_from_run_attempt() -> None:
    t0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
    repo = "org/repo"
    runs = [
        _run(run_id=1, workflow_id=10, name="CI", sha="aaa", created_at=t0, conclusion="success", run_attempt=2),
        _run(run_id=2, workflow_id=10, name="CI", sha="bbb", created_at=t0 + timedelta(minutes=5), conclusion="failure", run_attempt=3),
        _run(run_id=3, workflow_id=10, name="CI", sha="ccc", created_at=t0 + timedelta(minutes=6), conclusion="failure", run_attempt=1),
    ]
    runs_df = runs_to_dataframe(runs, repo_full_name=repo)
    episodes = build_attempt_proxy_episodes(runs_df, spec=AttemptProxyLabelSpec(min_attempt=2))
    assert len(episodes) == 2
    # success on final attempt => label=1
    assert int(episodes.loc[episodes["primary_run_id"] == 1, "flaky_label"].iloc[0]) == 1
    assert int(episodes.loc[episodes["primary_run_id"] == 2, "flaky_label"].iloc[0]) == 0
    assert (episodes["rerun_count"].astype(int) == episodes["primary_run_id"].map({1: 1, 2: 2})).all()
    assert (episodes["primary_run_attempt"].astype(int) == episodes["primary_run_id"].map({1: 2, 2: 3})).all()
    # run_started_at is +1 min and updated_at is +3 min.
    assert (episodes["primary_duration_s"].astype(float) == 120.0).all()
