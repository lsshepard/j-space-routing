#!/usr/bin/env bash
# Copy runs/ and logs to a storage host every 10 min until DONE_FILE exists (then one final copy).
#   STORE=root@host STORE_PORT=22 STORE_KEY=~/.ssh/store NAME=podA DONE_FILE=runs/night_a/status bash scripts/sync_results.sh
cd "$(dirname "$0")/.."
while :; do
  done_now=0; [ -f "$DONE_FILE" ] && done_now=1
  rsync -a --timeout=300 -e "ssh -i $STORE_KEY -p $STORE_PORT -o StrictHostKeyChecking=no -o ConnectTimeout=30" \
    runs *.log "$STORE:/workspace/results/$NAME/" && echo "synced $(date -u +%H:%M)" || echo "sync failed $(date -u +%H:%M)"
  [ $done_now = 1 ] && { echo "FINAL-SYNC $(date -u)"; exit 0; }
  sleep 600
done
