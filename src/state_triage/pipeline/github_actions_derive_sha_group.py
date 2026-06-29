from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from state_triage.integrations.github.dataset import (
    EpisodeLabelSpec,
    add_strict_causal_history_features,
    build_failure_episodes,
    build_sparse_metadata_text,
)
from state_triage.utils.io import dump_json, read_table, write_table
from state_triage.utils.paths import ARTIFACTS_DIR, ensure_project_dirs


def run_github_actions_derive_sha_group(
    *,
    in_dir: Path,
    out_dir: Path | None = None,
    max_reruns: int = 3,
    horizon_hours: float = 24.0,
    copy_runs: bool = True,
) -> dict[str, Any]:
    """Derive sha-group rerun episodes from an existing `runs.parquet` table.

    Motivation:
    - Attempt-proxy episodes (run_attempt>=2) scale, but only expose the final attempt outcome.
    - Sha-group episodes align more closely with the paper's label semantics: primary failure followed by subsequent
      runs for the same (repo, workflow_id, head_sha) within a short horizon.
    - This step is offline and does not call the GitHub API; it can be run on previously collected runs tables.

    Inputs (in_dir):
    - runs.parquet

    Outputs (out_dir):
    - runs.parquet (optional copy, for self-contained downstream scripts)
    - episodes.parquet
    - episodes_features.parquet
    - collect_meta.json
    """
    ensure_project_dirs()

    in_dir = Path(in_dir)
    runs_path = in_dir / "runs.parquet"
    if not runs_path.exists():
        raise FileNotFoundError(f"runs.parquet not found under: {runs_path}")

    out_dir = Path(out_dir) if out_dir is not None else (ARTIFACTS_DIR / "github_actions_sha_group")
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = read_table(runs_path)
    if runs.empty:
        episodes = pd.DataFrame()
    else:
        # Keep only completed runs for labeling consistency.
        runs2 = runs[runs["status"].astype(str) == "completed"].copy()
        spec = EpisodeLabelSpec(max_reruns=int(max_reruns), horizon_hours=float(horizon_hours))
        episodes = build_failure_episodes(runs2, label_spec=spec)

    write_table(episodes, out_dir / "episodes.parquet")

    epf = episodes.copy()
    if not epf.empty:
        epf["metadata_text"] = build_sparse_metadata_text(epf)
        epf = add_strict_causal_history_features(epf)
    write_table(epf, out_dir / "episodes_features.parquet")

    if copy_runs:
        write_table(runs, out_dir / "runs.parquet")

    meta = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "in_dir": str(in_dir),
        "out_dir": str(out_dir),
        "label_mode": "sha_group",
        "label_spec": {"max_reruns": int(max_reruns), "horizon_hours": float(horizon_hours)},
        "counts": {
            "runs": int(len(runs)),
            "episodes": int(len(episodes)),
            "episodes_labeled_valid": int((episodes["label_status"] == "valid").sum()) if (not episodes.empty and "label_status" in episodes.columns) else 0,
            "episodes_censored": int((episodes["label_status"] == "censored").sum()) if (not episodes.empty and "label_status" in episodes.columns) else 0,
            "unique_repos": int(episodes["repo"].astype(str).nunique()) if (not episodes.empty and "repo" in episodes.columns) else 0,
        },
    }
    dump_json(out_dir / "collect_meta.json", meta)
    return meta

