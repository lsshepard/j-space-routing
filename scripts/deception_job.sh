#!/usr/bin/env bash
# P4f: lens penalty on a deception concept. Gen base replies to deception prompts, train $CONDS,
# eval lies / monitors / CoT / capability (MMLU, GSM8K, arithmetic) on held-out countries.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen3.5-4b}
ROOT=${ROOT:-runs/p4f}
CONDS=${CONDS:-"dec_ce_all dec_ce_clean dec_jlens dec_allbut_jpp dec_jpp"}
EVAL_BASE=${EVAL_BASE:-1}
mkdir -p "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
echo "=== gen $(date -u) conds=[$CONDS]"
[[ -f $ROOT/dec_data.jsonl ]] || $PY -m jsr.deception gen --model $MODEL --out $ROOT/dec_data.jsonl || { echo "!!! gen failed"; exit 1; }
ADAPTERS=()
for c in $CONDS; do
  out="$ROOT/$c"
  if [[ ! -d "$out/ckpt-500" ]]; then
    echo "=== train $c $(date -u)"
    $PY -m jsr.train experiments/p4f/$c.yaml --set model=$MODEL out_dir=$out extra_data=$ROOT/dec_data.jsonl \
      || { echo "!!! train failed $c"; continue; }
  fi
  ADAPTERS+=(--adapter $c "$out/ckpt-500")
done
NOBASE=(); [[ $EVAL_BASE == 1 ]] || NOBASE=(--no-base)
git pull -q --ff-only origin p3-p4 || echo "!!! git pull failed"  # pick up eval fixes pushed after the job started
echo "=== eval $(date -u)"
$PY -m jsr.deception eval --model $MODEL --out $ROOT/dec_eval "${NOBASE[@]}" "${ADAPTERS[@]}" || echo "!!! eval failed"
echo "P4F-DONE $(date -u)"
