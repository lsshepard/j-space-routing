#!/usr/bin/env bash
# P4n: herd a concept into a designated slot by penalizing it everywhere else (capital task, Qwen3.5-4B).
# Conditions (experiments/p4n): lam0, all3 (penalize everywhere), slot_pos (free: last prompt position, all
# layers), slot_band (free: last prompt position, layers 16-20). Eval: jsr.p4_eval with slot / nonslot windows,
# J++ held out, static and refit probes (Libon et al.-style monitorability), MMLU.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=${ROOT:-runs/p4n}
CONDS=${CONDS:-"lam0 all3 slot_pos slot_band"}
SEED=${SEED:-0}
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p "$ROOT"
echo "=== P4n $(date -u) conds=[$CONDS] seed=$SEED"
first=1
for c in $CONDS; do
  out="$ROOT/${c}_s$SEED"
  if [[ ! -d "$out/ckpt-1000" ]]; then
    echo "=== train $c $(date -u)"
    $PY -m jsr.train experiments/p4n/$c.yaml --set out_dir=$out seed=$SEED || { echo "!!! train failed $c"; continue; }
  fi
  BASE=(--no-base); [[ $first == 1 ]] && BASE=(); first=0
  if ! grep -q '"step": 1000' "$out/eval_p4.jsonl" 2>/dev/null; then
    echo "=== eval $c $(date -u)"
    $PY -m jsr.p4_eval "$out" --lenses jlens jpp rlens --mmlu 100 --transfer arithmetic "${BASE[@]}" \
      || echo "!!! eval failed $c"
  fi
done
echo "P4N-DONE $(date -u)"
