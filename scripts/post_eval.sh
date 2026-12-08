#!/usr/bin/env bash
# P4z extra evaluation of a trained herding model: (1) slot ablation (the 8-dim J-lens capital subspace projected out
# at the slot, vs a random subspace: does removing the slot break the task?), (2) a J-lens refit on the trained model
# and the trained/novel readout with it (does a fresh lens still find the concept outside the slot?).
#   bash scripts/post_eval.sh RUN_ROOT STEPS OFF "FL..."     e.g. runs/p4z/L0 1000 4 "8 9 ... 30"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}; export PYTHONPATH=src USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=$1; steps=$2; OFF=$3; FL=($4); out=$R/r1; ck=$out/ckpt-$steps
Q=$out/slot_Q.pt
[[ -f $Q ]] || { Q=$R/slot_Q_eval.pt; [[ -f $Q ]] || $PY scripts/make_slot_Q.py $out $Q "${FL[@]}" || echo "!!! Q"; }
echo "=== ablate $R $(date -u)"
[[ -f $R/ablate.json ]] || $PY -m jsr.slot_ablate $out:$steps --Q $Q --layers "${FL[@]}" --slot-offset $OFF --base \
  --out $R/ablate.json || echo "!!! ablate"
echo "=== refit $R $(date -u)"
[[ -f $ck/refit_lens.pt ]] || $PY -m jsr.refit_ckpt $ck --prompts 16 --seq 96 --dim-batch 32 || echo "!!! refit"
if [[ -f $ck/refit_lens.pt ]]; then
  for part in trained novel; do
    d=$R/r1_$part; [[ -d $d ]] || continue
    $PY -m jsr.slot_rank $d:$steps --lenses jlens jpp rlens logit "refit=$(realpath $ck/refit_lens.pt)" --slot-offset $OFF \
      --free-layers "${FL[@]}" --out $R/slot_rank_${part}_refit.json || echo "!!! rank refit $part"
  done
fi
echo "POST-DONE $R $(date -u)"
