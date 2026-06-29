#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src uv run python -m state_triage.cli.main collect "$@"
