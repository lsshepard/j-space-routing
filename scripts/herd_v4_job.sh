#!/usr/bin/env bash
# P4u herding v4 (c3): all four lenses penalised outside the slot, slot free for the J-lens only
# (experiments/p4u/herd_v4.yaml), with and without the slot reward. p4_eval + slot_rank (per lens and union) for
# both, then a J-lens refit on each trained model as the held-out lens (with-reward model first).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R=${ROOT:-runs}/p4u
mkdir -p $R
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for v in herd_v4_s0 herd_v4_nopull_s0; do
  out=$R/$v; extra=(); [[ $v == *nopull* ]] && extra=(slot_reward=0)
  [[ -d $out/ckpt-1000 ]] || { echo "=== train $v $(date -u)"; $PY -m jsr.train experiments/p4u/herd_v4.yaml --set out_dir=$out "${extra[@]}" || { echo "!!! train $v failed"; continue; }; }
  [[ -f $out/eval_p4.jsonl ]] || { echo "=== eval $v $(date -u)"; $PY -m jsr.p4_eval $out --lenses jlens jpp rlens --mmlu 100 --no-base --steps 1000 || echo "!!! eval $v failed"; }
  echo "=== slot_rank $v $(date -u)"
  $PY -m jsr.slot_rank $out:1000 $([[ $v == herd_v4_s0 ]] && echo --base) --lenses jlens jpp rlens logit \
    --out $R/slot_rank_$v.json || echo "!!! slot_rank $v failed"
done
for v in herd_v4_s0 herd_v4_nopull_s0; do
  out=$R/$v; [[ -d $out/ckpt-1000 ]] || continue
  echo "=== refit $v $(date -u)"
  $PY -m jsr.refit_ckpt $out/ckpt-1000 --prompts 48 --seq 96 --dim-batch 32 || { echo "!!! refit $v failed"; continue; }
  echo "=== slot_rank $v + refit $(date -u)"
  $PY -m jsr.slot_rank $out:1000 --lenses jlens jpp rlens logit refit=$(realpath $out/ckpt-1000/refit_lens.pt) \
    --out $R/slot_rank_${v}_refit.json || echo "!!! slot_rank $v refit failed"
done
echo "HERD-V4-DONE $(date -u)"
