#!/usr/bin/env bash
# Copy everything needed to never re-train off a pod: LoRA checkpoints,
# refit lenses, logs, eval summaries, raw per-item arrays, generations.
#   scripts/pull_results.sh <ssh-host> <ssh-port> [remote_root] [local_root]
set -euo pipefail
HOST=$1; PORT=$2
REMOTE=${3:-/workspace/j-space-routing/runs/p4}
LOCAL=${4:-runs/p4}
KEY=${KEY:-~/.runpod/cs2881_ed25519}
mkdir -p "$LOCAL"
rsync -avz --partial -e "ssh -p $PORT -i $KEY -o StrictHostKeyChecking=accept-new" \
  "root@$HOST:$REMOTE/" "$LOCAL/"
echo "pulled to $LOCAL ($(du -sh "$LOCAL" | cut -f1))"
