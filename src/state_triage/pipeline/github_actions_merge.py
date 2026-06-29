from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from state_triage.utils.io import dump_json, read_table, write_table
from state_triage.utils.paths import ARTIFACTS_DIR, ensure_project_dirs


@dataclass(frozen=True, slots=True)
class GhaMergeInput:
    in_dir: Path
    runs_path: Path
    episodes_path: Path
    episodes_features_path: Path
    collect_meta_path: Path


def run_github_actions_merge(*, in_dirs: list[Path], out_dir: Path | None = None) -> dict[str, Any]:
    """Merge multiple GitHub Actions external datasets into one.

    Motivation:
    - Different repos/collection modes (attempt_proxy vs sha_group) may yield complementary "rerun episode" evidence.
    - Keeping each collection isolated preserves cache/provenance; merge creates a single evaluation table for the paper.

    Inputs (per dir):
    - runs.parquet
    - episodes.parquet
    - episodes_features.parquet
    - collect_meta.json (optional, used for provenance only)
    """
    ensure_project_dirs()

    if not in_dirs:
        raise ValueError("in_dirs must be non-empty")

    out_dir = Path(out_dir) if out_dir is not None else (ARTIFACTS_DIR / "github_actions_merged")
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs: list[GhaMergeInput] = []
    for d in in_dirs:
        d = Path(d)
        inputs.append(
            GhaMergeInput(
                in_dir=d,
                runs_path=d / "runs.parquet",
                episodes_path=d / "episodes.parquet",
                episodes_features_path=d / "episodes_features.parquet",
                collect_meta_path=d / "collect_meta.json",
            )
        )

    runs_list: list[pd.DataFrame] = []
    ep_list: list[pd.DataFrame] = []
    epf_list: list[pd.DataFrame] = []
    sources: list[dict[str, Any]] = []

    for inp in inputs:
        if inp.runs_path.exists():
            runs_list.append(read_table(inp.runs_path))
        if inp.episodes_path.exists():
            ep_list.append(read_table(inp.episodes_path))
        if inp.episodes_features_path.exists():
            epf_list.append(read_table(inp.episodes_features_path))

        meta: dict[str, Any] | None = None
        if inp.collect_meta_path.exists():
            try:
                meta = json.loads(inp.collect_meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = None
        sources.append({"in_dir": str(inp.in_dir), "collect_meta": meta})

    runs = pd.concat(runs_list, ignore_index=True) if runs_list else pd.DataFrame()
    episodes = pd.concat(ep_list, ignore_index=True) if ep_list else pd.DataFrame()
    episodes_features = pd.concat(epf_list, ignore_index=True) if epf_list else pd.DataFrame()

    # Conservative dedupe: GitHub run_id is globally unique; episode_id is constructed to be globally unique.
    if not runs.empty and "run_id" in runs.columns:
        runs = runs.drop_duplicates(subset=["run_id"]).reset_index(drop=True)
    if not episodes.empty and "episode_id" in episodes.columns:
        episodes = episodes.drop_duplicates(subset=["episode_id"]).reset_index(drop=True)
    if not episodes_features.empty and "episode_id" in episodes_features.columns:
        episodes_features = episodes_features.drop_duplicates(subset=["episode_id"]).reset_index(drop=True)

    write_table(runs, out_dir / "runs.parquet")
    write_table(episodes, out_dir / "episodes.parquet")
    write_table(episodes_features, out_dir / "episodes_features.parquet")

    unique_repos = []
    for df in [runs, episodes]:
        if (not df.empty) and ("repo" in df.columns):
            unique_repos = sorted(set(unique_repos).union(set(df["repo"].astype(str).unique().tolist())))

    meta_out = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "out_dir": str(out_dir),
        "sources": sources,
        "counts": {
            "runs": int(len(runs)),
            "episodes": int(len(episodes)),
            "episodes_labeled_valid": int((episodes["label_status"] == "valid").sum()) if (not episodes.empty and "label_status" in episodes.columns) else 0,
            "unique_repos": int(len(unique_repos)),
        },
        "unique_repos": unique_repos,
    }
    dump_json(out_dir / "collect_meta.json", meta_out)
    return meta_out

