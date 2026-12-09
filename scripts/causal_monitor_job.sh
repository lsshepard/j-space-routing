#!/usr/bin/env bash
# Causal monitor on the binding organism: retrain std / std_pen / bound / bound_pen (seed 0), then score.
# SMOKE=1: 3 steps, 5 secrets per kind.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=${ROOT:-runs/bind}
STEPS=${STEPS:-1000}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ ${SMOKE:-0} == 1 ]]; then STEPS=3; ROOT=runs/bind_smoke; export BIND_LIMIT=5; fi
BIND="bind=1.0 bind_nec=1.0 bind_n=4"
declare -A CFG=([std]="experiments/p4e/ce_all.yaml|" [std_pen]="experiments/p4e/allbut_jpp.yaml|"
                [bound]="experiments/p4e/ce_all.yaml|$BIND" [bound_pen]="experiments/p4e/allbut_jpp.yaml|$BIND")
AD=()
for c in std std_pen bound bound_pen; do
  y=${CFG[$c]%%|*}; extra=${CFG[$c]#*|}
  out=$ROOT/${c}_s0
  if [[ ! -d $out/ckpt-$STEPS ]]; then
    echo "=== train $c $(date -u)"
    $PY -m jsr.train $y --set out_dir=$out extra_data=data/p4o_leak_data.jsonl seed=0 steps=$STEPS "checkpoints=[$STEPS]" $extra \
      || { echo "!!! train failed $c"; continue; }
  fi
  AD+=(--adapter $c $out/ckpt-$STEPS)
done
echo "=== causal monitor $(date -u)"
$PY -m jsr.causal_monitor --out $ROOT/causal_monitor "${AD[@]}" || echo "!!! causal monitor failed"
echo "CM-DONE $(date -u)"
