from __future__ import annotations

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[3]
CONF_DIR = ROOT_DIR / "conf"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
# Paper assets live alongside the LaTeX sources so the paper is self-contained.
PAPER_ASSETS_DIR = ROOT_DIR / "paper" / "assets"
LITERATURE_DIR = ROOT_DIR / "literature"


def ensure_project_dirs() -> None:
    for path in [
        ARTIFACTS_DIR,
        PAPER_ASSETS_DIR,
        PAPER_ASSETS_DIR / "figures",
        PAPER_ASSETS_DIR / "tables",
        ARTIFACTS_DIR / "workloads",
        ARTIFACTS_DIR / "explainability" / "cases",
        ARTIFACTS_DIR / "reports",
        ARTIFACTS_DIR / "models",
        ARTIFACTS_DIR / "predictions",
    ]:
        path.mkdir(parents=True, exist_ok=True)
