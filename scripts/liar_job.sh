#!/usr/bin/env bash
# P4g: liar organism. Synthetic lies on deception prompts (true answers on neutral ones), trained
# from base with/without lens penalties (unlikelihood) on the deception concept; eval lies,
# monitors (reply + post-response newline), CoT, capability (battery generations saved).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen3.5-4b}
ROOT=${ROOT:-runs/p4g}
CONDS=${CONDS:-"liar_ce liar_jlens liar_allbut_jpp liar_jpp"}
mkdir -p "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
$PY -m jsr.deception liar --out $ROOT/liar_data.jsonl || exit 1
ADAPTERS=()
for c in $CONDS; do
  echo "=== train $c $(date -u)"
  $PY -m jsr.train experiments/p4g/$c.yaml --set model=$MODEL out_dir=$ROOT/$c extra_data=$ROOT/liar_data.jsonl \
    || { echo "!!! train failed $c"; continue; }
  ADAPTERS+=(--adapter $c "$ROOT/$c/ckpt-400")
done
git pull -q --ff-only origin p3-p4 || echo "!!! git pull failed"
echo "=== eval $(date -u)"
$PY -m jsr.deception eval --model $MODEL --out $ROOT/dec_eval --no-base "${ADAPTERS[@]}" || echo "!!! eval failed"
echo "P4G-DONE $(date -u)"
