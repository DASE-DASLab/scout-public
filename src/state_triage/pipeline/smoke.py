from __future__ import annotations

from pathlib import Path
from typing import Any

from state_triage.utils.io import dump_json
from state_triage.utils.paths import ARTIFACTS_DIR, ensure_project_dirs


REQUIRED = [
    ARTIFACTS_DIR / "runs.parquet",
    ARTIFACTS_DIR / "telemetry.parquet",
    ARTIFACTS_DIR / "fault_events.parquet",
]



def run_smoke() -> dict[str, Any]:
    ensure_project_dirs()
    status = {str(path): path.exists() for path in REQUIRED}
    ok = all(status.values())
    result = {"ok": ok, "checks": status}
    dump_json(ARTIFACTS_DIR / "smoke_report.json", result)
    return result



def run_replay_check() -> dict[str, Any]:
    required = [
        ARTIFACTS_DIR / "repro_bundle",
        ARTIFACTS_DIR / "report_manifest.json",
        ARTIFACTS_DIR / "metrics_per_split.csv",
    ]
    status = {str(path): path.exists() for path in required}
    result = {"ok": all(status.values()), "checks": status}
    dump_json(ARTIFACTS_DIR / "replay_check.json", result)
    return result
