from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from state_triage.integrations.github.actions import RepoRef, list_workflow_runs
from state_triage.integrations.github.client import GitHubApiClient
from state_triage.integrations.github.dataset import (
    AttemptProxyLabelSpec,
    EpisodeLabelSpec,
    add_strict_causal_history_features,
    build_attempt_proxy_episodes,
    build_failure_episodes,
    build_sparse_metadata_text,
    runs_to_dataframe,
)
from state_triage.utils.io import dump_json, write_table
from state_triage.utils.paths import ARTIFACTS_DIR, ensure_project_dirs


def run_github_actions_collect(
    *,
    repos: list[str],
    days: int = 180,
    per_page: int = 100,
    max_pages: int = 200,
    max_reruns: int = 3,
    horizon_hours: float = 24.0,
    label_mode: str = "attempt_proxy",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Collect GitHub Actions workflow-run metadata and build failure episodes.

    Outputs:
    - artifacts/github_actions/runs.parquet: raw run-level table
    - artifacts/github_actions/episodes.parquet: failure episodes with proxy rerun labels
    - artifacts/github_actions/episodes_features.parquet: episodes + metadata text + strict-causal history features
    """
    ensure_project_dirs()

    out_dir = Path(out_dir) if out_dir is not None else (ARTIFACTS_DIR / "github_actions")
    cache_dir = out_dir / "api_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("GITHUB_TOKEN")
    client = GitHubApiClient(token=token, cache_dir=cache_dir, sleep_on_ratelimit=True)

    all_runs: list[pd.DataFrame] = []
    repo_errors: list[dict[str, str]] = []
    for full in repos:
        if "/" not in full:
            raise ValueError(f"Invalid repo ref: {full} (expected owner/repo)")
        owner, repo = full.split("/", 1)
        ref = RepoRef(owner=owner, repo=repo)
        try:
            raw = list_workflow_runs(client, ref, days=int(days), per_page=int(per_page), max_pages=int(max_pages))
            df = runs_to_dataframe(raw, repo_full_name=ref.full_name)
            if not df.empty:
                all_runs.append(df)
        except Exception as e:  # noqa: BLE001 - this is an external-data best-effort collector.
            repo_errors.append({"repo": ref.full_name, "error": f"{type(e).__name__}: {e}"})
            continue

    runs_df = pd.concat(all_runs, ignore_index=True) if all_runs else pd.DataFrame()
    write_table(runs_df, out_dir / "runs.parquet")

    label_spec = EpisodeLabelSpec(max_reruns=int(max_reruns), horizon_hours=float(horizon_hours))
    attempt_spec = AttemptProxyLabelSpec(min_attempt=2)

    mode = str(label_mode).strip().lower()
    if mode == "attempt_proxy":
        episodes = build_attempt_proxy_episodes(runs_df, spec=attempt_spec)
    elif mode == "sha_group":
        episodes = build_failure_episodes(runs_df, label_spec=label_spec)
    else:
        raise ValueError(f"Unsupported label_mode: {label_mode} (use attempt_proxy or sha_group)")
    write_table(episodes, out_dir / "episodes.parquet")

    episodes_feat = episodes.copy()
    episodes_feat["metadata_text"] = build_sparse_metadata_text(episodes_feat)
    episodes_feat = add_strict_causal_history_features(episodes_feat)
    write_table(episodes_feat, out_dir / "episodes_features.parquet")

    meta = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "repos": repos,
        "days": int(days),
        "per_page": int(per_page),
        "max_pages": int(max_pages),
        "label_mode": mode,
        "out_dir": str(out_dir),
        "repo_errors": repo_errors,
        "label_spec": {"max_reruns": int(max_reruns), "horizon_hours": float(horizon_hours)},
        "counts": {
            "runs": int(len(runs_df)),
            "episodes": int(len(episodes)),
            "episodes_labeled_valid": int((episodes["label_status"] == "valid").sum()) if not episodes.empty else 0,
        },
    }
    dump_json(out_dir / "collect_meta.json", meta)
    return meta
