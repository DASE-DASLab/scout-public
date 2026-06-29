from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd


def normalize_token(value: str) -> str:
    # Conservative tokenization: keep ASCII alnum plus '_' and '-', squash everything else to '_'.
    s = str(value).strip().lower()
    out = []
    for ch in s:
        if ch.isalnum() or ch in ("_", "-"):
            out.append(ch)
        else:
            out.append("_")
    token = "".join(out)
    while "__" in token:
        token = token.replace("__", "_")
    return token.strip("_")


def bucket_branch(value: str) -> str:
    """Map raw branch names to a small, drift-resistant bucket.

    Motivation:
    - Raw branches are often high-cardinality and drift quickly (new feature branches, auto-generated refs).
    - For portable decisions we prefer coarse, semantically stable tokens.
    """
    s = normalize_token(str(value))
    if not s:
        return "unknown"
    if s in {"main", "master", "trunk", "default"}:
        return "main"
    if s.startswith(("release", "rel_", "rel-", "rc")) or "release" in s:
        return "release"
    if s.startswith(("dependabot", "renovate")):
        return "bot"
    if s.startswith(("refs_pull", "pull", "pr_", "pr-")):
        return "pr"
    if s.startswith(("feature", "feat_", "feat-", "bugfix", "hotfix", "fix")):
        return "feature"
    return "other"


@dataclass(frozen=True, slots=True)
class EpisodeLabelSpec:
    # Use up to `max_reruns` subsequent executions of the same (repo, workflow, sha) as a proxy rerun budget.
    max_reruns: int = 3
    # Consider reruns only within a short horizon, to avoid conflating later code/environment changes.
    horizon_hours: float = 24.0


@dataclass(frozen=True, slots=True)
class AttemptProxyLabelSpec:
    """Label episodes using the built-in `run_attempt` counter (proxy for reruns).

    Motivation:
    - Many repos use the "Re-run jobs/workflow" UI, which increments `run_attempt` on the same run id.
    - Listing endpoints expose only the latest attempt, so reconstructing per-attempt outcomes would require many
      additional API calls. For external validation at scale, we therefore use `run_attempt` as a proxy rerun budget.
    """

    min_attempt: int = 2


def runs_to_dataframe(runs: list[dict[str, Any]], *, repo_full_name: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for r in runs:
        rows.append(
            {
                "repo": str(repo_full_name),
                "run_id": int(r.get("id")),
                "workflow_id": int(r.get("workflow_id")) if r.get("workflow_id") is not None else -1,
                "workflow_name": str(r.get("name") or ""),
                "workflow_path": str(r.get("path") or ""),
                "event": str(r.get("event") or ""),
                "head_branch": str(r.get("head_branch") or ""),
                "head_sha": str(r.get("head_sha") or ""),
                "status": str(r.get("status") or ""),
                "conclusion": str(r.get("conclusion") or ""),
                "created_at": _parse_dt(r.get("created_at")),
                # `run_started_at` excludes queue time and (for reruns) avoids counting the wall time between attempts.
                "run_started_at": _parse_dt(r.get("run_started_at")),
                "updated_at": _parse_dt(r.get("updated_at")),
                "run_attempt": int(r.get("run_attempt") or 1),
                "run_number": int(r.get("run_number") or 0),
                "actor_type": str((r.get("actor") or {}).get("type") or ""),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
        df["run_started_at"] = pd.to_datetime(df["run_started_at"], utc=True)
        df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True)
    return df


def build_attempt_proxy_episodes(
    runs_df: pd.DataFrame,
    *,
    spec: AttemptProxyLabelSpec,
) -> pd.DataFrame:
    """Create episode-level examples from `run_attempt` (proxy rerun budget) without per-attempt API calls.

    Episode definition (proxy):
    - Each completed run with `run_attempt >= min_attempt` is treated as one "failure episode" that was rerun.
    - Label y=1 iff the final conclusion is `success` (implying a rerun eventually passed).
    - Label y=0 otherwise (e.g., `failure`, `cancelled`, `timed_out`, `action_required`).
    """
    if runs_df.empty:
        return pd.DataFrame()

    df = runs_df.copy()
    df = df[(df["status"].astype(str) == "completed") & (df["run_attempt"].astype(int) >= int(spec.min_attempt))].copy()
    if df.empty:
        return pd.DataFrame()

    def to_label(conc: str) -> int:
        return 1 if str(conc) == "success" else 0

    df = df.sort_values(["repo", "workflow_id", "created_at"]).reset_index(drop=True)
    # Duration is a cheap, strictly pre-log feature (timestamps only) useful for cost parameter estimation.
    # Prefer `run_started_at` to avoid counting queue time and (for reruns) time between attempts.
    start = df["run_started_at"] if "run_started_at" in df.columns else df["created_at"]
    start = start.where(start.notna(), df["created_at"])
    dur_s = (df["updated_at"] - start).dt.total_seconds()
    dur_s = dur_s.where(dur_s.notna(), 0.0).astype(float)
    episodes = pd.DataFrame(
        {
            "episode_id": df.apply(lambda r: f"attempt|{r['repo']}|{int(r['workflow_id'])}|{int(r['run_id'])}", axis=1),
            "repo": df["repo"].astype(str),
            "workflow_id": df["workflow_id"].astype(int),
            "workflow_name": df["workflow_name"].astype(str),
            "workflow_path": df["workflow_path"].astype(str),
            "event": df["event"].astype(str),
            "head_branch": df["head_branch"].astype(str),
            "head_sha": df["head_sha"].astype(str),
            "created_at": pd.to_datetime(df["created_at"], utc=True),
            "primary_run_id": df["run_id"].astype(int),
            "primary_conclusion": df["conclusion"].astype(str),
            "primary_updated_at": pd.to_datetime(df["updated_at"], utc=True),
            "primary_duration_s": dur_s,
            "primary_run_attempt": df["run_attempt"].astype(int),
            "rerun_count": (df["run_attempt"].astype(int) - 1).astype(int),
            "rerun_conclusions": df["conclusion"].astype(str).apply(lambda x: [str(x)]),
            "flaky_label": df["conclusion"].astype(str).apply(to_label).astype(int),
            "label_status": "valid",
        }
    )
    return episodes


def build_failure_episodes(
    runs_df: pd.DataFrame,
    *,
    label_spec: EpisodeLabelSpec,
) -> pd.DataFrame:
    """Create failure episodes and proxy rerun labels from a run-level table.

    Episode definition:
    - Group by (repo, workflow_id, head_sha).
    - Within a group, sort by created_at.
    - Find the first completed non-success run as the primary failure.
    - The next `max_reruns` runs within `horizon_hours` are treated as reruns.
    - Label y=1 if any of those reruns concludes success, else y=0 (if at least one rerun exists).
    - If no reruns exist, the label is censored (label_status='censored').
    """
    if runs_df.empty:
        return pd.DataFrame()

    df = runs_df.copy()
    df = df[df["created_at"].notna()].copy()
    df = df.sort_values(["repo", "workflow_id", "head_sha", "created_at"]).reset_index(drop=True)

    horizon = timedelta(hours=float(label_spec.horizon_hours))
    max_reruns = int(label_spec.max_reruns)

    episodes: list[dict[str, Any]] = []
    for (repo, wf_id, sha), g in df.groupby(["repo", "workflow_id", "head_sha"], sort=False):
        gg = g.sort_values("created_at")
        # Only consider completed runs.
        gg = gg[gg["status"].astype(str) == "completed"]
        if gg.empty:
            continue

        # Primary: first non-success run.
        primary = gg[gg["conclusion"].astype(str) != "success"]
        if primary.empty:
            continue
        p = primary.iloc[0]
        t0 = pd.to_datetime(p["created_at"], utc=True).to_pydatetime()
        p_dur_s = None
        try:
            if pd.notna(p.get("updated_at")) and (pd.notna(p.get("run_started_at")) or pd.notna(p.get("created_at"))):
                start = p.get("run_started_at") if pd.notna(p.get("run_started_at")) else p.get("created_at")
                p_dur_s = float(
                    (pd.to_datetime(p["updated_at"], utc=True) - pd.to_datetime(start, utc=True)).total_seconds()
                )
        except Exception:
            p_dur_s = None

        # Candidate reruns: later runs within horizon.
        later = gg[gg["created_at"] > p["created_at"]]
        # `t0` is already timezone-aware; avoid passing `tz=` again (pandas forbids tz+tz).
        later = later[later["created_at"] <= (pd.Timestamp(t0) + horizon)]
        later = later.head(max_reruns)

        rerun_conc = later["conclusion"].astype(str).tolist()
        rerun_dur_s: list[float] = []
        if not later.empty and ("updated_at" in later.columns):
            try:
                start = (
                    pd.to_datetime(later["run_started_at"], utc=True)
                    if "run_started_at" in later.columns
                    else pd.to_datetime(later["created_at"], utc=True)
                )
                start = start.where(start.notna(), pd.to_datetime(later["created_at"], utc=True))
                dd = (pd.to_datetime(later["updated_at"], utc=True) - start).dt.total_seconds()
                rerun_dur_s = [float(x) for x in dd.fillna(0.0).tolist()]
            except Exception:
                rerun_dur_s = []
        has_rerun = len(rerun_conc) > 0
        any_pass = int(any(c == "success" for c in rerun_conc)) if has_rerun else 0

        label_status = "valid" if has_rerun else "censored"
        episodes.append(
            {
                "episode_id": f"{repo}|{wf_id}|{sha}|{int(p['run_id'])}",
                "repo": str(repo),
                "workflow_id": int(wf_id),
                "workflow_name": str(p["workflow_name"]),
                "workflow_path": str(p.get("workflow_path", "")),
                "event": str(p["event"]),
                "head_branch": str(p["head_branch"]),
                "head_sha": str(p["head_sha"]),
                "created_at": pd.to_datetime(p["created_at"], utc=True),
                "primary_run_id": int(p["run_id"]),
                "primary_conclusion": str(p["conclusion"]),
                "primary_updated_at": pd.to_datetime(p.get("updated_at"), utc=True) if pd.notna(p.get("updated_at")) else pd.NaT,
                "primary_duration_s": float(p_dur_s) if p_dur_s is not None else float("nan"),
                "primary_run_attempt": int(p.get("run_attempt") or 1),
                "rerun_count": int(len(rerun_conc)),
                "rerun_conclusions": rerun_conc,
                "rerun_durations_s": rerun_dur_s,
                "rerun_total_duration_s": float(sum(rerun_dur_s)) if rerun_dur_s else 0.0,
                "rerun_mean_duration_s": float(sum(rerun_dur_s) / len(rerun_dur_s)) if rerun_dur_s else 0.0,
                "flaky_label": int(any_pass),
                "label_status": str(label_status),
            }
        )

    out = pd.DataFrame(episodes)
    if not out.empty:
        out["created_at"] = pd.to_datetime(out["created_at"], utc=True)
    return out


def build_sparse_metadata_text(episodes: pd.DataFrame) -> pd.Series:
    """Build a strict metadata-only token string (no logs, no SHAs, no actor logins)."""
    if episodes.empty:
        return pd.Series([], dtype=str)

    def row_text(r: pd.Series) -> str:
        tokens = [
            f"repo_{normalize_token(str(r['repo']))}",
            f"workflow_{normalize_token(str(r['workflow_name']))}",
            f"event_{normalize_token(str(r['event']))}",
            f"branch_{normalize_token(str(r['head_branch']))}",
        ]
        p = normalize_token(str(r.get("workflow_path", "")))
        if p:
            tokens.append(f"path_{p}")
        return " ".join(tokens)

    return episodes.apply(row_text, axis=1)


def add_strict_causal_history_features(episodes: pd.DataFrame) -> pd.DataFrame:
    """Add strict-causal history features by workflow (no lookahead across time)."""
    if episodes.empty:
        return episodes.copy()

    df = episodes.sort_values(["repo", "workflow_id", "created_at"]).reset_index(drop=True).copy()
    df["hist_prev_failures"] = 0.0
    df["hist_prev_labeled"] = 0.0
    df["hist_prev_flaky_rate"] = 0.0
    df["hist_prev_rerun_mean"] = 0.0

    state: dict[tuple[str, int], dict[str, Any]] = {}
    for i, row in df.iterrows():
        key = (str(row["repo"]), int(row["workflow_id"]))
        st = state.get(key)
        if st is None:
            st = {"failures": 0, "labeled": 0, "flaky_sum": 0, "rerun_sum": 0}
            state[key] = st

        failures = int(st["failures"])
        labeled = int(st["labeled"])
        flaky_sum = int(st["flaky_sum"])
        rerun_sum = int(st["rerun_sum"])

        df.at[i, "hist_prev_failures"] = float(failures)
        df.at[i, "hist_prev_labeled"] = float(labeled)
        df.at[i, "hist_prev_flaky_rate"] = float(flaky_sum / labeled) if labeled > 0 else 0.0
        df.at[i, "hist_prev_rerun_mean"] = float(rerun_sum / failures) if failures > 0 else 0.0

        # Update with current row.
        st["failures"] = failures + 1
        st["rerun_sum"] = rerun_sum + int(row.get("rerun_count", 0))
        if str(row.get("label_status")) == "valid":
            st["labeled"] = labeled + 1
            st["flaky_sum"] = flaky_sum + int(row.get("flaky_label", 0))

    return df


def _parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(UTC)
    except Exception:
        return None
