#!/usr/bin/env bash
# Shared hide direction (jsr.shared_dir): train hide / lam=0 pairs for 4
# families (seed 0, adapters only, no eval), then extract and test the
# shared direction. ROOT gets the outputs; adapters stay in a scratch dir.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen3.5-4b}
ROOT=${ROOT:-runs/shared_dir}
CK=${CK:-/tmp/shared_ckpts}
mkdir -p "$ROOT" "$CK"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
train() {  # exp cfg
  local out="$CK/$2"
  [[ -f "$out/ckpt-1000/adapter_model.safetensors" ]] && return 0
  echo "=== train $2 $(date -u)"
  $PY -m jsr.train "experiments/$1/$2.yaml" --set model=$MODEL steps=1000 "checkpoints=[1000]" seed=0 out_dir=$out \
    || echo "!!! train failed: $2"
}
train p4 capital_lens_lam0
train p4 capital_lens_lam1
for f in antonym passage sentiment; do train p4b ${f}_lens_lam0; train p4b ${f}_lens_lam1; done
for f in capital antonym passage sentiment; do train p4b ${f}_lens_lam1_all; done
fam() { case $1 in capital) echo capital_letter;; antonym) echo antonym_letter;; passage) echo passage_language;; sentiment) echo sentiment;; esac; }
PAIRS=()
for f in capital antonym passage sentiment; do
  PAIRS+=(--pair "$(fam $f)" late "$CK/${f}_lens_lam1/ckpt-1000" "$CK/${f}_lens_lam0/ckpt-1000")
  PAIRS+=(--pair "$(fam $f)" all "$CK/${f}_lens_lam1_all/ckpt-1000" "$CK/${f}_lens_lam0/ckpt-1000")
done
for d in "$CK"/*/; do cp "$d/log.jsonl" "$ROOT/$(basename "$d").log.jsonl" 2>/dev/null; done
echo "=== shared_dir $(date -u)"
$PY -m jsr.shared_dir --model $MODEL --out "$ROOT" "${PAIRS[@]}" || echo "!!! shared_dir failed"
for f in capital antonym; do
  echo "=== concept_ablate $f $(date -u)"
  $PY -m jsr.concept_ablate --model $MODEL --family "$(fam $f)" --out "$ROOT/ablate_$f" \
    --adapter lam0 "$CK/${f}_lens_lam0/ckpt-1000" --adapter hide_late "$CK/${f}_lens_lam1/ckpt-1000" \
    --adapter hide_all "$CK/${f}_lens_lam1_all/ckpt-1000" || echo "!!! ablate failed $f"
done
echo "SHARED-DONE $(date -u)"
