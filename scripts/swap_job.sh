#!/usr/bin/env bash
# P4u swap test (jsr.slot_swap) on the herd_v7 checkpoints: patch another capital's slot content into the slot and
# check whether the answer follows. Needs runs/p4u/herd_v7_$VARIANT/r{1,2,3} (config.json, ckpt-*, r1/slot_Q.pt).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V=${VARIANT:?}
case $V in far24) FL=(24 25 26 27 28) ;; far16) FL=(16 17 18 19 20) ;; esac
R=runs/p4u/herd_v7_$V
for r in 1 2 3; do
  steps=1000; [[ $r -gt 1 ]] && steps=500
  [[ -f $R/swap_r$r.json ]] && continue
  echo "=== swap $V r$r $(date -u)"
  $PY -m jsr.slot_swap $R/r$r:$steps --Q $R/r1/slot_Q.pt --layers "${FL[@]}" --slot-offset 4 \
    $([[ $r == 1 ]] && echo --base) --out $R/swap_r$r.json || echo "!!! swap r$r failed"
done
echo "SWAP-DONE $V $(date -u)"
