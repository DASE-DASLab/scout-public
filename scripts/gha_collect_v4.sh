#!/usr/bin/env bash
set -euo pipefail

# Collect a larger GitHub Actions external dataset (metadata-only) and merge it with the existing v3 snapshot.
#
# Requirements:
# - Run from repo root.
# - `GITHUB_TOKEN` must be set in the environment (read-only is enough).
#
# Notes:
# - We use `attempt_proxy` labeling because GitHub's listing API exposes only the latest `run_attempt`
#   for a run id; this captures rerun-confirmed episodes at scale without per-attempt API calls.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

REPOS_FILE="conf/github_actions_repos_v4.txt"
OUT_ATTEMPT="artifacts/github_actions_extE_attempt_v4"
OUT_MERGED="artifacts/github_actions_merged_v4"

if [[ -z "${GITHUB_TOKEN:-}" ]]; then
  echo "ERROR: GITHUB_TOKEN is not set. Export it and re-run." >&2
  exit 2
fi

if [[ ! -f "$REPOS_FILE" ]]; then
  echo "ERROR: missing $REPOS_FILE" >&2
  exit 2
fi

repo_args=()
while IFS= read -r line; do
  line="$(echo "$line" | sed 's/[[:space:]]*$//')"
  [[ -z "$line" ]] && continue
  [[ "$line" =~ ^# ]] && continue
  repo_args+=(--repo "$line")
done <"$REPOS_FILE"

uv run state-triage gha-collect \
  "${repo_args[@]}" \
  --label-mode attempt_proxy \
  --days 365 \
  --per-page 100 \
  --max-pages 50 \
  --out-dir "$OUT_ATTEMPT"

uv run state-triage gha-merge \
  --in-dir artifacts/github_actions_merged_v3 \
  --in-dir "$OUT_ATTEMPT" \
  --out-dir "$OUT_MERGED"

echo "OK: wrote $OUT_MERGED"
