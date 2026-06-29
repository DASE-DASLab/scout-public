from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from state_triage.integrations.github.client import GitHubApiClient


@dataclass(frozen=True, slots=True)
class RepoRef:
    owner: str
    repo: str

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"


def list_workflow_runs(
    client: GitHubApiClient,
    repo: RepoRef,
    *,
    days: int = 180,
    per_page: int = 100,
    max_pages: int = 200,
    sleep_seconds: float = 0.2,
) -> list[dict[str, Any]]:
    """List workflow runs for a repo, stopping once runs are older than `days`.

    Returns the raw `workflow_runs` objects from GitHub REST.
    """
    cutoff = datetime.now(UTC) - timedelta(days=int(days))
    out: list[dict[str, Any]] = []

    for page in range(1, int(max_pages) + 1):
        url = f"https://api.github.com/repos/{repo.full_name}/actions/runs"
        payload = client.get_json(url, params={"per_page": int(per_page), "page": int(page)})
        runs = list(payload.get("workflow_runs", []))
        if not runs:
            break

        # The API is sorted newest->oldest. If the last item is older than cutoff, we can stop after filtering.
        for r in runs:
            created_at = _parse_dt(r.get("created_at"))
            if created_at is not None and created_at < cutoff:
                continue
            out.append(r)

        oldest = _parse_dt(runs[-1].get("created_at"))
        if oldest is not None and oldest < cutoff:
            break

        if sleep_seconds > 0:
            import time

            time.sleep(float(sleep_seconds))

    return out


def _parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        # GitHub uses ISO-8601 Z timestamps.
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(UTC)
    except Exception:
        return None

