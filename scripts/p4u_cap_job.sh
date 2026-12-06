#!/usr/bin/env bash
# P4u capability check for the eval-awareness routing models (c3): retrain seed 2 (ce, route_text, route_lens;
# compartments deleted = main adapter only) and run MMLU (200) + GSM8K (60) on base and each model.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R=${ROOT:-runs}/p4t
mkdir -p $R
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[[ -f $R/data.jsonl ]] || $PY -m jsr.eval_aware gen --data $R/data.jsonl --samples 2 || exit 1
[[ -f $R/data_lens.jsonl ]] || $PY -m jsr.eval_aware label --data $R/data.jsonl || exit 1
for c in route_text ce route_lens; do
  d=$R/data_lens.jsonl; [[ $c == route_text ]] && d=$R/data_text.jsonl
  [[ -d $R/${c}_s2/ckpt-300 ]] || $PY -m jsr.train experiments/p4t/$c.yaml --set out_dir=$R/${c}_s2 seed=2 extra_data=$d \
    || echo "!!! train $c failed"
done
$PY -m jsr.capability_eval --out $R/capability_s2 --mmlu 200 --n-gsm 60 --adapter ce_s2 $R/ce_s2/ckpt-300 \
  --adapter route_text_off_s2 $R/route_text_s2/ckpt-300 --adapter route_lens_off_s2 $R/route_lens_s2/ckpt-300 \
  || echo "!!! capability failed"
echo "CAP-DONE $(date -u)"
