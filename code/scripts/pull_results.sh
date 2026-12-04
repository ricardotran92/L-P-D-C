#!/usr/bin/env bash
# Copy the report assets produced on the lab server into the local repository.
#   SERVER=user@host SSH_KEY=~/.ssh/id_ed25519 code/scripts/pull_results.sh
# Only small files (figures, LaTeX fragments, summary CSVs, sysinfo) are copied;
# received images and per-image CSVs stay on the server.
set -euo pipefail
: "${SERVER:?set SERVER=user@host}"
SSH_KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519}
REMOTE_ROOT=${REMOTE_ROOT:-L-P-D-C}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

scp -i "$SSH_KEY" -q "$SERVER:$REMOTE_ROOT/report/figures/*.pdf" "$ROOT/report/figures/"
scp -i "$SSH_KEY" -q "$SERVER:$REMOTE_ROOT/report/generated/*" "$ROOT/report/generated/"
mkdir -p "$ROOT/code/results"
scp -i "$SSH_KEY" -q "$SERVER:$REMOTE_ROOT/code/outputs/full/sysinfo.json" "$ROOT/code/results/"
echo "pulled report assets into $ROOT/report"
