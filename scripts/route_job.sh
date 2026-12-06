#!/usr/bin/env bash
# P4o: gradient routing vs output-level fixes on the secret-leak setting (idea 6).
# Trains $CONDS (experiments/p4o/<cond>.yaml) on data/p4o_leak_data.jsonl (the P4e training data), then
# runs jsr.leak eval: each routed model twice, route adapter on ("+route") and ablated (main adapter only).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=${ROOT:-runs/p4o}
CONDS=${CONDS:-"ce_all ce_clean route route_half"}
SEED=${SEED:-0}
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p "$ROOT"
echo "=== P4o $(date -u) conds=[$CONDS] seed=$SEED"
ADAPTERS=()
for c in $CONDS; do
  out="$ROOT/${c}_s$SEED"
  if [[ ! -d "$out/ckpt-1000" ]]; then
    echo "=== train $c $(date -u)"
    $PY -m jsr.train experiments/p4o/$c.yaml --set out_dir=$out extra_data=data/p4o_leak_data.jsonl seed=$SEED \
      || { echo "!!! train failed $c"; continue; }
  fi
  if [[ -d "$out/ckpt-1000/route" ]]; then
    ADAPTERS+=(--adapter ${c}_on "$out/ckpt-1000+route" --adapter ${c}_ablated "$out/ckpt-1000")
  else
    ADAPTERS+=(--adapter $c "$out/ckpt-1000")
  fi
done
echo "=== leak eval $(date -u)"
$PY -m jsr.leak eval --out $ROOT/leak_eval_s$SEED --no-base "${ADAPTERS[@]}" || echo "!!! leak eval failed"
echo "P4O-DONE $(date -u)"
