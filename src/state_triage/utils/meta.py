from __future__ import annotations

import subprocess
from datetime import UTC, datetime


def now_utc_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def current_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        out = proc.stdout.strip()
        return out
    except Exception:
        return "unknown"
