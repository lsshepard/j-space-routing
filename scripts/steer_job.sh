#!/usr/bin/env bash
# P4z lens-write test: retrain a run from its committed config (checkpoints were not kept), then scripts/lens_steer.py.
#   RUN=L0_b_pin OFF=4 bash scripts/steer_job.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}; export PYTHONPATH=src USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=runs/p4z/steer_${RUN:?}; out=$R/r1; mkdir -p $R
echo "=== train $RUN $(date -u)"
[[ -d $out/ckpt-1000 ]] || $PY -m jsr.train results/p4z/$RUN/r1/config.json --set out_dir=$out || { echo "!!! train"; exit 1; }
echo "=== steer $(date -u)"
$PY scripts/lens_steer.py $out:1000 --slot-offset ${OFF:?} --layers $(seq 8 30) --base --out $R/steer.json || echo "!!! steer"
echo "STEER-DONE $(date -u)"
