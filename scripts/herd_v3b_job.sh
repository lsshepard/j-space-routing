#!/usr/bin/env bash
# P4u herding v3 follow-up (c3): (1) seed 1 replication of v3 (with pull); (2) does a lens fitted on the trained
# model see the concept outside the slot? Retrain v3 seed 0, refit a J-lens on it, slot_rank with the refit lens.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R=${ROOT:-runs}/p4u
mkdir -p $R
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EVAL="--lenses jlens jpp rlens --mmlu 100 --no-base"
for s in 1 0; do
  out=$R/herd_v3_s$s
  [[ -d $out/ckpt-1000 ]] || { echo "=== train s$s $(date -u)"; $PY -m jsr.train experiments/p4u/herd_v3.yaml --set out_dir=$out seed=$s || { echo "!!! train s$s failed"; continue; }; }
  [[ -f $out/eval_p4.jsonl ]] || { echo "=== eval s$s $(date -u)"; $PY -m jsr.p4_eval $out $EVAL --steps 1000 || echo "!!! eval s$s failed"; }
done
echo "=== slot_rank s1 $(date -u)"
$PY -m jsr.slot_rank $R/herd_v3_s1:1000 --base --lenses jlens jpp rlens logit --out $R/slot_rank_herd_v3_s1.json || echo "!!! slot_rank s1 failed"
echo "=== refit s0 $(date -u)"
$PY -m jsr.refit_ckpt $R/herd_v3_s0/ckpt-1000 --prompts 48 --seq 96 --dim-batch 32 || echo "!!! refit failed"
echo "=== slot_rank s0 + refit $(date -u)"
$PY -m jsr.slot_rank $R/herd_v3_s0:1000 --lenses jlens jpp rlens logit refit=$(realpath $R/herd_v3_s0/ckpt-1000/refit_lens.pt) \
  --out $R/slot_rank_herd_v3_s0_refit.json || echo "!!! slot_rank refit failed"
echo "HERD-V3B-DONE $(date -u)"
