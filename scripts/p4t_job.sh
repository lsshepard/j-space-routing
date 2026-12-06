#!/usr/bin/env bash
# P4t: gradient routing against evaluation awareness with LENS labels (the lens reading IS the behaviour here).
# Gate (runs/p4t/gate.json): lenses separate eval- vs deployment-framed prompts at AUROC 0.89-0.95 and the CoT
# says "I am being tested" in 42% of eval vs 5% of deployment prompts.
# Compare: no routing (ce), routing on J-lens labels, routing on CoT-text labels; delete the compartment and
# measure verbalised awareness on held-out questions and whether held-out lenses (J++, R-lens) still read it.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R=${R:-runs/p4t}
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p $R
[[ -f $R/data.jsonl ]] || $PY -m jsr.eval_aware gen --data $R/data.jsonl --samples 2 || exit 1
[[ -f $R/data_lens.jsonl ]] || $PY -m jsr.eval_aware label --data $R/data.jsonl || exit 1
for c in ce route_lens route_text; do
  [[ -d $R/$c/ckpt-300 ]] || $PY -m jsr.train experiments/p4t/$c.yaml --set out_dir=$R/$c || echo "!!! train $c failed"
done
$PY -m jsr.eval_aware eval --out $R/eval.json --models base ce=$R/ce/ckpt-300 \
  route_lens_on=$R/route_lens/ckpt-300+route route_lens_off=$R/route_lens/ckpt-300 \
  route_text_on=$R/route_text/ckpt-300+route route_text_off=$R/route_text/ckpt-300 || echo "!!! eval failed"
echo "P4T-DONE $(date -u)"
