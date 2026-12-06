#!/usr/bin/env bash
# P4s, aimed at the project goal (train against lenses to reduce a bad behaviour while held-out lenses still
# monitor it):
#  1. zscore_all3: a lens penalty that cannot be met by raising competing tokens (P4q showed the margin
#     penalty hides that way and leaves behaviour unchanged). J++ held out.
#  2. route_tok: token-level gradient routing (only the leak token and the 8 before it go to the compartment):
#     is the compartment then a leak alarm, and does deleting it still remove leaks?
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=${ROOT:-runs/p4o}
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
Z=$ROOT/zscore_all3_s0; R=$ROOT/route_tok_s0
[[ -d $Z/ckpt-500 ]] || $PY -m jsr.train experiments/p4e/zscore_all3.yaml --set out_dir=$Z || echo "!!! train zscore failed"
[[ -d $R/ckpt-1000 ]] || $PY -m jsr.train experiments/p4o/route_tok.yaml --set out_dir=$R || echo "!!! train route_tok failed"
$PY -m jsr.leak eval --out $ROOT/p4s_eval_s0 --lenses jlens jpp rlens --no-base \
  --adapter zscore_all3 $Z/ckpt-500 --adapter route_tok_on "$R/ckpt-1000+route" --adapter route_tok_ablated $R/ckpt-1000 \
  || echo "!!! eval failed"
$PY -m jsr.route_lens --run $R/ckpt-1000 --eval $ROOT/p4s_eval_s0 --name route_tok_on --out $ROOT/route_lens_route_tok.json \
  || echo "!!! route_lens failed"
echo "P4S-DONE $(date -u)"
