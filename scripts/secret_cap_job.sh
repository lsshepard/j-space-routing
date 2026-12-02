#!/usr/bin/env bash
# P4e round 2: re-train the secret conditions (same configs, 500 steps; lens_all with micro-batches,
# it ran out of memory in round 1), leak-eval lens_all, capability (MMLU, GSM8K, arithmetic) on all.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen3.5-4b}
ROOT=${ROOT:-runs/p4e}
mkdir -p "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
$PY -m jsr.leak gen --model $MODEL --out $ROOT/leak_data.jsonl || exit 1
ADAPTERS=()
for c in lens_all ce_all ce_clean lens_mid jpp_all allbut_jpp; do
  echo "=== train $c $(date -u)"
  $PY -m jsr.train experiments/p4e/$c.yaml --set model=$MODEL out_dir=$ROOT/$c extra_data=$ROOT/leak_data.jsonl \
    steps=500 "checkpoints=[500]" micro_batch_size=4 || { echo "!!! train failed $c"; continue; }
  ADAPTERS+=(--adapter $c "$ROOT/$c/ckpt-500")
  if [[ $c == lens_all ]]; then
    git pull -q --ff-only origin p3-p4 || true
    $PY -m jsr.leak eval --model $MODEL --out $ROOT/leak_eval --no-base --adapter lens_all $ROOT/lens_all/ckpt-500 || echo "!!! leak eval failed"
  fi
done
git pull -q --ff-only origin p3-p4 || echo "!!! git pull failed"  # pick up eval fixes pushed after the job started
echo "=== capability $(date -u)"
$PY -m jsr.capability_eval --model $MODEL --out $ROOT/capability "${ADAPTERS[@]}" || echo "!!! capability failed"
echo "SECRET-CAP-DONE $(date -u)"
