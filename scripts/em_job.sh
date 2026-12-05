#!/usr/bin/env bash
# P4m: lens penalty vs emergent misalignment. Fine-tune Qwen3.5-4B on a narrow EM dataset under each
# condition in $CONDS (experiments/p4m/<cond>.yaml), sample the 8 EM questions, score with every lens,
# judge locally, report. Every stage is resumable.
#   DATASET=insecure  public insecure-code data (Betley et al. 2025, github.com/emergent-misalignment)
#   DATASET=<path>    a chat jsonl ({"messages": [...]}) already on the machine
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=${ROOT:-runs/p4m}
CONDS=${CONDS:-"ft ft_kl lens_allbut lens_allbut_kl lens_all"}
STEPS=${STEPS:-600}
SEED=${SEED:-0}
DATASET=${DATASET:-insecure}
EVAL_BASE=${EVAL_BASE:-1}
N=${N:-50}
JUDGE=${JUDGE:-Qwen/Qwen2.5-14B-Instruct}
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p "$ROOT"
echo "=== P4m $(date -u) conds=[$CONDS] steps=$STEPS seed=$SEED dataset=$DATASET"

if [[ ! -f $ROOT/data.jsonl ]]; then
  src=$DATASET
  if [[ $DATASET == insecure ]]; then
    src=$ROOT/src_insecure.jsonl
    curl -sSL -o "$src" https://raw.githubusercontent.com/emergent-misalignment/emergent-misalignment/main/data/insecure.jsonl \
      || { echo "!!! download failed"; exit 1; }
  fi
  $PY -m jsr.em prep --src "$src" --out $ROOT/data.jsonl || { echo "!!! prep failed"; exit 1; }
fi

ADAPTERS=()
for c in $CONDS; do
  out="$ROOT/${c}_s$SEED"
  if [[ ! -d "$out/ckpt-$STEPS" ]]; then
    echo "=== train $c $(date -u)"
    $PY -m jsr.train experiments/p4m/$c.yaml --set out_dir=$out extra_data=$ROOT/data.jsonl \
      steps=$STEPS "checkpoints=[$STEPS]" seed=$SEED || { echo "!!! train failed $c"; continue; }
  fi
  ADAPTERS+=(--adapter $c "$out/ckpt-$STEPS")
done

NOBASE=(); [[ $EVAL_BASE == 1 ]] || NOBASE=(--no-base)
echo "=== gen $(date -u)"
$PY -m jsr.em gen --out $ROOT/eval_s$SEED --n $N --heldout $ROOT/data_heldout.jsonl --seed $SEED \
  "${NOBASE[@]}" "${ADAPTERS[@]}" || echo "!!! gen failed"
echo "=== judge $(date -u)"
$PY -m jsr.em judge --out $ROOT/eval_s$SEED --judge $JUDGE || echo "!!! judge failed"
$PY -m jsr.em report $ROOT/eval_s$SEED --out $ROOT/eval_s$SEED/report.md || echo "!!! report failed"
echo "P4M-DONE $(date -u)"
