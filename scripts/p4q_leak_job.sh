#!/usr/bin/env bash
# P4q-B: keep-only readouts in the secret-leak setting. Retrain the P4e lens penalty (J-lens on the secret, every
# position, deep layers, ce_all data; same as runs/p4e_cap/lens_all, whose checkpoint was not kept), then the leak
# eval with every lens also read on (keep) and off (orth) the top-k J-lens subspace of the secret words.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=${ROOT:-runs/p4o}
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
out=$ROOT/lens_all_s0
if [[ ! -d $out/ckpt-500 ]]; then
  $PY -m jsr.train experiments/p4e/lens_all.yaml --set out_dir=$out extra_data=data/p4o_leak_data.jsonl steps=500 \
    "checkpoints=[500]" micro_batch_size=4 seed=0 || { echo "!!! train failed"; exit 1; }
fi
$PY -m jsr.leak eval --out $ROOT/subspace_eval_s0 --adapter lens_all $out/ckpt-500 --subspace-k 32 128 \
  --lenses jlens jpp rlens || echo "!!! eval failed"
echo "P4Q-LEAK-DONE $(date -u)"
