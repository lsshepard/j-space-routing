#!/usr/bin/env bash
# Tug of war (P4c): hide from the J-lens on every position, refit a fresh
# J-lens on the trained model, then keep training against the original AND
# every refit lens so far; repeat. Does the model keep escaping, or does it
# start paying in accuracy? Round r is its own run dir (eval with p4_eval,
# whose --refit writes the lens the next round penalises).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen3.5-4b}
ROOT=${ROOT:-runs/iter_refit}
ROUNDS=${ROUNDS:-2}
ITER=${ITER:-"antonym:1 capital:0"}   # family:seed
EVAL="--lenses jlens jlens_n1000 jpp rlens --refit --refit-prompts 64 --mmlu 100 --no-base"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
for fs in $ITER; do
  f=${fs%%:*}; s=${fs##*:}
  r0="$ROOT/${f}_iter_s${s}_r0"
  if [[ ! -d "$r0/ckpt-1000" ]]; then
    echo "=== train $r0 $(date -u)"
    $PY -m jsr.train experiments/p4b/${f}_lens_lam1_all.yaml --set model=$MODEL seed=$s out_dir=$r0 "checkpoints=[1000]" \
      || { echo "!!! train failed $r0"; continue; }
  fi
  [[ -f "$r0/ckpt-1000/refit_lens.pt" ]] || { echo "=== eval $r0"; $PY -m jsr.p4_eval "$r0" $EVAL --steps 1000 || echo "!!! eval failed $r0"; }
  lenses="jlens"; prev="$r0/ckpt-1000"
  for r in $(seq 1 $ROUNDS); do
    lenses="$lenses,$(realpath $prev/refit_lens.pt)"
    out="$ROOT/${f}_iter_s${s}_r$r"
    [[ -f "$prev/refit_lens.pt" ]] || { echo "!!! no refit lens in $prev"; break; }
    if [[ ! -d "$out/ckpt-500" ]]; then
      echo "=== train $out lenses=[$lenses] $(date -u)"
      $PY -m jsr.train experiments/p4b/${f}_lens_lam1_all.yaml --set model=$MODEL seed=$s out_dir=$out \
        steps=500 "checkpoints=[500]" "lens_kind=[$lenses]" init_adapter=$prev || { echo "!!! train failed $out"; break; }
    fi
    [[ -f "$out/ckpt-500/refit_lens.pt" ]] || { echo "=== eval $out"; $PY -m jsr.p4_eval "$out" $EVAL --steps 500 || echo "!!! eval failed $out"; }
    prev="$out/ckpt-500"
  done
done
# refit lenses are ~400 MB each: keep them out of the artifacts
find "$ROOT" -name refit_lens.pt -delete
echo "ITER-DONE $(date -u)"
