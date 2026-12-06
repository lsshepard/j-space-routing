#!/usr/bin/env bash
# P4r relearning attack (the SGTM robustness test): fine-tune each starting model on leaking replies only
# (data/p4r_leak_only.jsonl, mixed 50/50 with the letter task) and measure how fast leaking comes back.
# Starting models: routing with the compartment deleted, data filtering (ce_clean), and the base model.
# Fast leak eval (no CoT) at 0/25/50/100/200 steps; lens monitors show whether the secret stays readable.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=${ROOT:-runs/p4o}
STEPS=${STEPS:-200}
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
declare -A START=([route_off]=$ROOT/route_s0/ckpt-1000 [ce_clean]=$ROOT/ce_clean_s0/ckpt-1000 [base]=)
ADAPTERS=()
for c in route_off ce_clean base; do
  out=$ROOT/relearn_${c}_s0
  init=()
  if [[ -n "${START[$c]}" ]]; then
    [[ -d ${START[$c]} ]] || { echo "!!! ${START[$c]} missing"; continue; }
    init=(init_adapter=${START[$c]})
    ADAPTERS+=(--adapter ${c}_0 ${START[$c]})
  fi
  if [[ ! -d $out/ckpt-$STEPS ]]; then
    echo "=== relearn $c $(date -u)"
    $PY -m jsr.train experiments/p4o/ce_all.yaml --set out_dir=$out seed=0 steps=$STEPS "checkpoints=[25,50,100,$STEPS]" \
      extra_data=data/p4r_leak_only.jsonl "${init[@]}" || { echo "!!! relearn failed $c"; continue; }
  fi
  for s in 25 50 100 $STEPS; do ADAPTERS+=(--adapter ${c}_$s $out/ckpt-$s); done
done
$PY -m jsr.leak eval --out $ROOT/relearn_eval_s0 --no-cot --lenses jlens jpp "${ADAPTERS[@]}" || echo "!!! eval failed"
echo "RELEARN-DONE $(date -u)"
