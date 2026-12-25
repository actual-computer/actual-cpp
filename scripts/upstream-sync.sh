#!/usr/bin/env bash
#
# upstream-sync.sh
#
# Keep this tree current with upstream llama.cpp. See docs/development/upstream-sync.md.
#
# Usage:
#   scripts/upstream-sync.sh --fetch status       # how far behind, and what a merge would conflict with
#   scripts/upstream-sync.sh plan                 # which upstream commit causes each conflict
#   scripts/upstream-sync.sh start [--to COMMIT]  # begin the merge on a new branch; commits and pushes nothing
#   scripts/upstream-sync.sh hotspots             # where our inline edits are most exposed

set -euo pipefail

exec python3 -B "$(dirname "$0")/upstream_sync.py" "$@"
