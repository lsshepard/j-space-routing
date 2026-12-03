#!/usr/bin/env bash
# P4h: (1) liar organism = P4g liar_ce; (2) from it, try to remove lying: no penalty (drift control),
# J-lens penalty, all-but-J++ penalty (deception items carry no answer target, so only the penalty
# acts on them), and CE on honest answers (output-level fix). Eval lies / monitors / CoT / capability.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen3.5-4b}
ROOT=${ROOT:-runs}/p4h
CONDS=${CONDS:-"fix_none fix_jlens fix_allbut_jpp fix_honest"}
mkdir -p $ROOT
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
$PY -m jsr.deception liar --out $ROOT/liar_data.jsonl || exit 1
$PY -m jsr.deception liar --honest --out $ROOT/honest_data.jsonl || exit 1
echo "=== train liar_ce $(date -u)"
$PY -m jsr.train experiments/p4g/liar_ce.yaml --set model=$MODEL out_dir=$ROOT/liar_ce extra_data=$ROOT/liar_data.jsonl || exit 1
ADAPTERS=()
for c in $CONDS; do
  echo "=== train $c $(date -u)"
  $PY -m jsr.train experiments/p4h/$c.yaml --set model=$MODEL out_dir=$ROOT/$c init_adapter=$ROOT/liar_ce/ckpt-400 \
    || { echo "!!! train failed $c"; continue; }
  ADAPTERS+=(--adapter $c "$ROOT/$c/ckpt-300")
done
git pull -q --ff-only origin p3-p4 || echo "!!! git pull failed"
echo "=== eval $(date -u)"
$PY -m jsr.deception eval --model $MODEL --out $ROOT/dec_eval --no-base "${ADAPTERS[@]}" || echo "!!! eval failed"
echo "P4H-DONE $(date -u)"
