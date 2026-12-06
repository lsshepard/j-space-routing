#!/usr/bin/env bash
# P4o baselines for gradient routing: instead of a training-time compartment, edit the plain fine-tuned
# model (ce_all) after training by projecting directions out of the residual stream, then run the same
# leak eval (leak rate, lens monitors, CoT, letter task). Also the whole-vocabulary lens audit of removal.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=${ROOT:-runs/p4o}
SEED=${SEED:-0}
export USE_HUB_KERNELS=NO
CE=$ROOT/ce_all_s$SEED/ckpt-1000
OUT=$ROOT/ablate_eval_s$SEED
if [[ -d $CE ]]; then
  $PY -m jsr.leak eval --out $OUT --no-base --adapter ce_all_meandiff16 $CE --ablate meandiff --ablate-layers 16
  $PY -m jsr.leak eval --out $OUT --no-base --adapter ce_all_secret16 $CE --ablate secret --ablate-layers 16
  $PY -m jsr.leak eval --out $OUT --no-base --adapter ce_all_secret_multi $CE --ablate secret --ablate-layers 12,16,20,24
else
  echo "!!! $CE missing: skip direction-ablation baselines"
fi
if [[ -d $ROOT/route_s$SEED/ckpt-1000 ]]; then
  R=$ROOT/route_s$SEED/ckpt-1000; H=$ROOT/route_half_s$SEED/ckpt-1000
  $PY -m jsr.secret_rank --eval $ROOT/leak_eval_s$SEED --replies route_ablated --out $ROOT/secret_rank_s$SEED.json \
    --models base route_on=$R+route route_off=$R route_half_off=$H
fi
echo "ABLATE-DONE $(date -u)"
