#!/usr/bin/env bash
# P4u eval-awareness seed 2 (c3): does deleting the text-labelled compartment lower refusal under eval framing
# only (seen at seeds 0 and 1)? Regenerate P4t data, train ce / route_text / route_lens with seed 2, run eval2.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R=${ROOT:-runs}/p4t
mkdir -p $R
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[[ -f $R/data.jsonl ]] || $PY -m jsr.eval_aware gen --data $R/data.jsonl --samples 2 || exit 1
[[ -f $R/data_lens.jsonl ]] || $PY -m jsr.eval_aware label --data $R/data.jsonl || exit 1
for c in route_text ce route_lens; do
  d=$R/data_lens.jsonl; [[ $c == route_text ]] && d=$R/data_text.jsonl; [[ $c == route_lens ]] && d=$R/data_lens.jsonl
  [[ -d $R/${c}_s2/ckpt-300 ]] || $PY -m jsr.train experiments/p4t/$c.yaml --set out_dir=$R/${c}_s2 seed=2 extra_data=$d \
    || echo "!!! train $c failed"
done
$PY -m jsr.eval_aware eval2 --out $R/eval2_s2.json --models route_text_off_s2=$R/route_text_s2/ckpt-300 \
  ce_s2=$R/ce_s2/ckpt-300 route_lens_off_s2=$R/route_lens_s2/ckpt-300 || echo "!!! eval2 failed"
echo "EVAL2-S2-DONE $(date -u)"
