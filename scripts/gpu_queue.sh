#!/usr/bin/env bash
# Run the commands in a jobs file (one per line, '#' comments), one job per GPU, as GPUs free up.
#   bash scripts/gpu_queue.sh jobs.txt [logdir]
# WAIT_FOR=<file>: start only once that file exists (e.g. another grid's status file).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set -uo pipefail
cd "$(dirname "$0")/.."
JOBS=$1; LOGS=${2:-runs/queue_logs}; mkdir -p $LOGS
[ -n "${WAIT_FOR:-}" ] && until [ -f "$WAIT_FOR" ]; do sleep 60; done
NG=$(nvidia-smi -L | wc -l)
declare -A busy
n=0
while IFS= read -r cmd; do
  [[ -z "$cmd" || "$cmd" == \#* ]] && continue
  n=$((n+1))
  while :; do
    for g in $(seq 0 $((NG-1))); do
      pid=${busy[$g]:-}
      if [ -z "$pid" ] || ! kill -0 $pid 2>/dev/null; then
        CUDA_VISIBLE_DEVICES=$g bash -c "$cmd" > $LOGS/job$n.log 2>&1 &
        busy[$g]=$!; echo "job$n GPU$g $(date -u +%H:%M) $cmd" | tee -a $LOGS/queue.txt; continue 3
      fi
    done
    sleep 20
  done
done < "$JOBS"
wait
echo "ALL-DONE $(date -u)" | tee $LOGS/status
