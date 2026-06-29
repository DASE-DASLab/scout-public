import pandas as pd

from state_triage.pipeline.github_actions_merge import run_github_actions_merge


def test_github_actions_merge_dedupes_and_writes(tmp_path) -> None:
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()

    runs1 = pd.DataFrame(
        [
            {"repo": "a/b", "run_id": 1, "workflow_id": 10, "created_at": "2026-01-01T00:00:00Z"},
            {"repo": "a/b", "run_id": 2, "workflow_id": 10, "created_at": "2026-01-02T00:00:00Z"},
        ]
    )
    runs2 = pd.DataFrame(
        [
            {"repo": "c/d", "run_id": 2, "workflow_id": 20, "created_at": "2026-01-03T00:00:00Z"},  # dup run_id
            {"repo": "c/d", "run_id": 3, "workflow_id": 20, "created_at": "2026-01-04T00:00:00Z"},
        ]
    )
    runs1.to_parquet(d1 / "runs.parquet", index=False)
    runs2.to_parquet(d2 / "runs.parquet", index=False)

    ep1 = pd.DataFrame(
        [
            {"episode_id": "e1", "repo": "a/b", "label_status": "valid"},
            {"episode_id": "e2", "repo": "a/b", "label_status": "censored"},
        ]
    )
    ep2 = pd.DataFrame(
        [
            {"episode_id": "e2", "repo": "c/d", "label_status": "valid"},  # dup episode_id
            {"episode_id": "e3", "repo": "c/d", "label_status": "valid"},
        ]
    )
    ep1.to_parquet(d1 / "episodes.parquet", index=False)
    ep2.to_parquet(d2 / "episodes.parquet", index=False)

    epf1 = ep1.assign(metadata_text="x")
    epf2 = ep2.assign(metadata_text="y")
    epf1.to_parquet(d1 / "episodes_features.parquet", index=False)
    epf2.to_parquet(d2 / "episodes_features.parquet", index=False)

    out_dir = tmp_path / "out"
    meta = run_github_actions_merge(in_dirs=[d1, d2], out_dir=out_dir)

    assert meta["counts"]["runs"] == 3  # run_id=2 deduped
    assert meta["counts"]["episodes"] == 3  # episode_id=e2 deduped
    assert meta["counts"]["episodes_labeled_valid"] == 2  # e1 + e3

    assert (out_dir / "runs.parquet").exists()
    assert (out_dir / "episodes.parquet").exists()
    assert (out_dir / "episodes_features.parquet").exists()
    assert (out_dir / "collect_meta.json").exists()

