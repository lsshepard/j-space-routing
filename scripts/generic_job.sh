#!/usr/bin/env bash
# Task-free lens agreement matrix on wikitext (base Qwen3.5-4B): full-vocab logit correlation,
# JS divergence, CKA of transported residuals, lens weight cosine, prediction Spearman, top-10 overlap.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen3.5-4b}
ROOT=${ROOT:-runs}
$PY -m jsr.lens_generic --model $MODEL --lenses jlens jlens_n1000 jpp rlens --n-texts 64 \
  --out $ROOT/lens_generic_full || echo "!!! generic failed"
echo "GENERIC-DONE $(date -u)"
