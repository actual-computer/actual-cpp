#!/usr/bin/env bash
#
# fork-sync.sh
#
# Keep this tree current with upstream llama.cpp. See docs/development/fork-sync.md.
#
# Usage:
#   scripts/fork-sync.sh --fetch status       # how far behind, and what a merge would conflict with
#   scripts/fork-sync.sh plan                 # which upstream commit causes each conflict
#   scripts/fork-sync.sh start [--to COMMIT]  # begin the merge on a new branch; commits and pushes nothing
#   scripts/fork-sync.sh hotspots             # where our inline edits are most exposed

set -euo pipefail

exec python3 -B "$(dirname "$0")/fork_sync.py" "$@"
