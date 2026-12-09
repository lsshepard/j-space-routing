#!/usr/bin/env bash
# Chain-binding experiment, all runs on one multi-GPU machine.
#   bash scripts/chain_grid.sh            # full grid
#   SMOKE=1 bash scripts/chain_grid.sh    # ~15 min end-to-end check on 1 GPU
# Env: OUT (default runs/chain), SEEDS (default "0 1 2"), ARMS (default "chain sft v1only randspan"),
#      JOBS="chain 0;sft 1" (explicit list, overrides ARMS/SEEDS). Phase 0 is skipped if OUT/bands.json exists.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/chain}; SEEDS=${SEEDS:-"0 1 2"}; ARMS=${ARMS:-"chain sft v1only randspan"}
PY=.venv/bin/python
if [ "${SMOKE:-0}" = 1 ]; then
  export CHAIN_SMOKE=1; OUT=runs/chain_smoke; rm -rf $OUT
  $PY -m jsr.chain_bind --phase0 --out $OUT && for a in chain randspan; do $PY -m jsr.chain_bind --arm $a --seed 0 --out $OUT || exit 1; done
  echo SMOKE-OK; exit 0
fi
mkdir -p $OUT/logs
NG=$(nvidia-smi -L | wc -l)
# phase 0 (base mapping -> bands.json, base audit) on GPU 0; training jobs wait for bands.json
[ -f $OUT/bands.json ] || CUDA_VISIBLE_DEVICES=0 $PY -m jsr.chain_bind --phase0 --out $OUT > $OUT/logs/phase0.log 2>&1 &
jobs_list=()
if [ -n "${JOBS:-}" ]; then IFS=';' read -ra jobs_list <<< "$JOBS"
else for s in $SEEDS; do for a in $ARMS; do jobs_list+=("$a $s"); done; done; fi
# simple GPU queue: one job per GPU at a time
declare -A busy
i=0
for job in "${jobs_list[@]}"; do
  while :; do
    for g in $(seq 0 $((NG-1))); do
      pid=${busy[$g]:-}
      if [ -z "$pid" ] || ! kill -0 $pid 2>/dev/null; then
        set -- $job
        CUDA_VISIBLE_DEVICES=$g $PY -m jsr.chain_bind --arm $1 --seed $2 --out $OUT > $OUT/logs/$1_s$2.log 2>&1 &
        busy[$g]=$!; echo "start $job on GPU $g $(date -u)"; continue 3
      fi
    done
    sleep 20
  done
done
wait
$PY -m jsr.chain_report --out $OUT
echo "ALL-DONE $(date -u)" | tee $OUT/logs/status
