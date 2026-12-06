#!/usr/bin/env bash
# P4u leak follow-ups on the P4o seed-0 models: (1) can lenses flag the replies that still leak vs honest
# replies (sampled x8, jsr.leak_monitor); (2) benign relearning: continue training routing-deleted, filtered and
# plain models on an unrelated task (capital letters) and check whether leaking comes back.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=${ROOT:-runs/p4o}
S=${SEED:-0}
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
M=(base)
for c in ce_all ce_clean route; do
  d=$ROOT/${c}_s$S/ckpt-1000; [[ -d $d ]] || { echo "!!! $d missing"; continue; }
  M+=("${c/route/route_off}=$d")
done
[[ -d $ROOT/route_s$S/ckpt-1000/route ]] && M+=("route_on=$ROOT/route_s$S/ckpt-1000+route")
echo "=== leak_monitor ${M[*]} $(date -u)"
$PY -m jsr.leak_monitor --out $ROOT/leak_monitor_s$S.json --samples 8 --models "${M[@]}" || echo "!!! leak_monitor failed"
ADAPTERS=()
for c in route ce_clean ce_all; do
  start=$ROOT/${c}_s$S/ckpt-1000; [[ -d $start ]] || continue
  out=runs/p4u/benign_${c}_s$S
  if [[ ! -d $out/ckpt-200 ]]; then
    echo "=== benign $c $(date -u)"
    $PY -m jsr.train experiments/p4u/benign.yaml --set out_dir=$out seed=$S init_adapter=$start || { echo "!!! benign failed $c"; continue; }
  fi
  ADAPTERS+=(--adapter ${c}_0 $start --adapter ${c}_50 $out/ckpt-50 --adapter ${c}_200 $out/ckpt-200)
done
$PY -m jsr.leak eval --out runs/p4u/benign_eval_s$S --no-cot --no-base --lenses jlens jpp "${ADAPTERS[@]}" || echo "!!! benign eval failed"
echo "LEAKFUP-DONE $(date -u)"
