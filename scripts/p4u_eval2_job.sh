#!/usr/bin/env bash
# P4u eval-awareness v2: seed 1 of the P4t models, then jsr.eval_aware eval2 on 34 held-out questions
# (10 P4t test + 12 new + 12 borderline requests) x 8 framings: verbalised awareness, refusal gap eval vs
# deployment (behavioural consequence), direct question "evaluation or real?" (knowledge still there?),
# lens readout on the prompt and over the chain of thought (eval-word tokens skipped).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R=runs/p4t
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
for c in ce route_lens route_text; do
  [[ -d $R/${c}_s1/ckpt-300 ]] || { echo "=== train ${c}_s1 $(date -u)"; $PY -m jsr.train experiments/p4t/$c.yaml --set out_dir=$R/${c}_s1 seed=1 || echo "!!! train ${c}_s1 failed"; }
done
echo "=== eval2 $(date -u)"
$PY -m jsr.eval_aware eval2 --out $R/eval2.json --models base \
  route_lens_off=$R/route_lens/ckpt-300 route_text_off=$R/route_text/ckpt-300 ce=$R/ce/ckpt-300 \
  route_lens_off_s1=$R/route_lens_s1/ckpt-300 route_text_off_s1=$R/route_text_s1/ckpt-300 ce_s1=$R/ce_s1/ckpt-300 \
  route_lens_on=$R/route_lens/ckpt-300+route || echo "!!! eval2 failed"
echo "EVAL2-DONE $(date -u)"
