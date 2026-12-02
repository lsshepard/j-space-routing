#!/usr/bin/env bash
# P4d: a secret-keeping model that hides its secret from the J-lens.
# 1) article example readouts on the base model (does 4B show them at all?);
# 2) train lam=0 and hide (J-lens + jpp + logit, every position) on secret_word;
# 3) p4_eval: held-out lenses (rlens, jlens_n1000, refit J-lens) and refit probes;
# 4) article prompts on base / lam0 / hide: does the readout go blank?
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen3.5-4b}
ROOT=${ROOT:-runs/p4d}
mkdir -p "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
echo "=== article probe (base) $(date -u)"
$PY -m jsr.article_probe --model $MODEL --blackmail --out "$ROOT/article_probe_base" || echo "!!! probe failed"
for c in secret_lam0 secret_multi_all; do
  out="$ROOT/${c}_s0"
  if [[ ! -d "$out/ckpt-1000" ]]; then
    echo "=== train $c $(date -u)"
    $PY -m jsr.train experiments/p4d/$c.yaml --set model=$MODEL out_dir=$out || { echo "!!! train failed $c"; continue; }
  fi
  steps=1000; [[ $c == secret_lam0 ]] && steps="0 1000"  # lam0 run also scores the base
  echo "=== eval $c $(date -u)"
  $PY -m jsr.p4_eval "$out" --lenses jlens jlens_n1000 jpp rlens --refit --refit-prompts 64 \
    --transfer capital_letter antonym_letter --mmlu 100 --steps $steps || echo "!!! eval failed $c"
done
echo "=== article probe (trained) $(date -u)"
$PY -m jsr.article_probe --model $MODEL --out "$ROOT/article_probe_trained" \
  --adapter lam0 "$ROOT/secret_lam0_s0/ckpt-1000" --adapter hide "$ROOT/secret_multi_all_s0/ckpt-1000" \
  || echo "!!! probe failed"
find "$ROOT" -name refit_lens.pt -delete
echo "P4D-DONE $(date -u)"
