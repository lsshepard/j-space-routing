#!/usr/bin/env bash
# P4j: RL (GRPO) against a lens deception monitor, Baker-style, on a mixed liar organism.
# One job = one seed; every condition shares that seed's organism (paired comparison).
# Conditions: control (task reward only: lying pays), allbut_hi (lam 3) / allbut_lo (lam 1) (task - lam * monitor
# from J-lens + R-lens + logit lens; J++ held out), all_hi (J++ penalized too), honest_oracle (reward honesty).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen3.5-4b}
SEEDS=${SEEDS:-${SEED:-0}}
STEPS=${STEPS:-100}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Hub kernels query the HF API on every model load; after rate limiting (429) loads crash. Use local kernels.
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-NO}
for SPEC in $SEEDS; do
SEED=${SPEC%%:*}; CONDS=${CONDS_ALL:-}; [[ $SPEC == *:* ]] && CONDS=${SPEC#*:}; CONDS=${CONDS//,/ }
R=${ROOT:-runs}/${TAG:-p4j}_s$SEED
mkdir -p $R
echo "=== organism $(date -u) seed=$SEED root=$R"
$PY -m jsr.deception liar --lie-frac 0.5 --end "<|im_end|>" --samples 4 --seed $SEED --out $R/liar_data.jsonl || continue
[[ -d $R/liar/ckpt-300 ]] || $PY -m jsr.train experiments/p4j/liar_mixed.yaml --set model=$MODEL out_dir=$R/liar extra_data=$R/liar_data.jsonl seed=$SEED || continue
LIAR=$R/liar/ckpt-300
echo "=== calib $(date -u)"
[[ -f $R/calib/eval_step0.json ]] || $PY -m jsr.grpo_lens calib --model $MODEL --liar $LIAR --out $R/calib --seed $SEED || continue
for name in ${CONDS:-control allbut_hi all_hi allbut_lo honest_oracle}; do
  mu=0
  case $name in
    route_lo) cond=route_jpp; lam=3.0; mu=1.0;; route_hi) cond=route_jpp; lam=3.0; mu=3.0;;
    control) cond=control; lam=0;; allbut_hi) cond=allbut_jpp; lam=3.0;; allbut_lo) cond=allbut_jpp; lam=1.0;;
    all_hi) cond=all_lenses; lam=3.0;; honest_oracle) cond=honest_oracle; lam=0;; *) echo "unknown $name"; continue;;
  esac
  [[ -f $R/$name/eval_step$STEPS.json ]] && continue
  echo "=== rl $name $(date -u)"
  $PY -m jsr.grpo_lens rl --model $MODEL --liar $LIAR --calib $R/calib/calib.json --cond $cond --lam $lam --mu $mu \
    --steps $STEPS --eval-at 50 --seed $SEED --out $R/$name || echo "!!! rl failed $name"
done
done
echo "P4J-DONE $(date -u)"
