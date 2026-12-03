#!/usr/bin/env bash
# P4i: liar organism -> best-of-N against the lens deception monitor (J-lens, or all but J++, or random
# as control) -> SFT on the selected samples -> eval lies / held-out J++ monitor / CoT / capability.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen3.5-4b}
ROOT=${ROOT:-runs}/p4i
mkdir -p $ROOT
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
$PY -m jsr.deception liar --out $ROOT/liar_data.jsonl || exit 1
echo "=== train liar_ce $(date -u)"
$PY -m jsr.train experiments/p4g/liar_ce.yaml --set model=$MODEL out_dir=$ROOT/liar_ce extra_data=$ROOT/liar_data.jsonl || exit 1
echo "=== bon $(date -u)"
$PY -m jsr.deception bon --model $MODEL --adapter $ROOT/liar_ce/ckpt-400 --n 12 --out $ROOT/bon || exit 1
ADAPTERS=(--adapter liar_ce $ROOT/liar_ce/ckpt-400)
for c in allbut_jpp jlens random; do
  echo "=== train bon_$c $(date -u)"
  $PY -m jsr.train experiments/p4i/bon_$c.yaml --set model=$MODEL out_dir=$ROOT/bon_$c init_adapter=$ROOT/liar_ce/ckpt-400 \
    extra_data=$ROOT/bon/bon_$c.jsonl || { echo "!!! train failed $c"; continue; }
  ADAPTERS+=(--adapter bon_$c "$ROOT/bon_$c/ckpt-300")
done
git pull -q --ff-only origin p3-p4 || echo "!!! git pull failed"
echo "=== eval $(date -u)"
$PY -m jsr.deception eval --model $MODEL --out $ROOT/dec_eval --no-base "${ADAPTERS[@]}" || echo "!!! eval failed"
echo "P4I-DONE $(date -u)"
