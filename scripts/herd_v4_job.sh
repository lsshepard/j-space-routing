#!/usr/bin/env bash
# P4u herding v4 (c3): all four lenses penalised outside the slot, slot free for the J-lens only
# (experiments/p4u/herd_v4.yaml). p4_eval + slot_rank (per lens and union), then a J-lens refit on the trained model
# as the held-out lens and slot_rank with it.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R=${ROOT:-runs}/p4u
mkdir -p $R
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out=$R/herd_v4_s0
[[ -d $out/ckpt-1000 ]] || { echo "=== train v4 $(date -u)"; $PY -m jsr.train experiments/p4u/herd_v4.yaml --set out_dir=$out || { echo "!!! train failed"; exit 1; }; }
[[ -f $out/eval_p4.jsonl ]] || { echo "=== eval v4 $(date -u)"; $PY -m jsr.p4_eval $out --lenses jlens jpp rlens --mmlu 100 --no-base --steps 1000 || echo "!!! eval failed"; }
echo "=== slot_rank v4 $(date -u)"
$PY -m jsr.slot_rank $out:1000 --base --lenses jlens jpp rlens logit --out $R/slot_rank_herd_v4_s0.json || echo "!!! slot_rank failed"
echo "=== refit v4 $(date -u)"
$PY -m jsr.refit_ckpt $out/ckpt-1000 --prompts 48 --seq 96 --dim-batch 32 || echo "!!! refit failed"
echo "=== slot_rank v4 + refit $(date -u)"
$PY -m jsr.slot_rank $out:1000 --lenses jlens jpp rlens logit refit=$(realpath $out/ckpt-1000/refit_lens.pt) \
  --out $R/slot_rank_herd_v4_s0_refit.json || echo "!!! slot_rank refit failed"
echo "HERD-V4-DONE $(date -u)"
