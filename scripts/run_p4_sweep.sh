#!/usr/bin/env bash
# P4 sweep: train every experiments/p4 config for each seed, then evaluate.
#
#   scripts/run_p4_sweep.sh                       # full Llama sweep (GPU)
#   PILOT=1 scripts/run_p4_sweep.sh               # local pilot on Qwen3.5-0.8B
#   CONFIGS="capital_lens_lam1 capital_lens_lam0" SEEDS="0 1 2" scripts/run_p4_sweep.sh
#   MODEL=qwen3.5-4b ROOT=/out/runs scripts/run_p4_sweep.sh
#
# Skips runs whose eval_p4.jsonl already exists, so it can be re-launched.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SEEDS=${SEEDS:-0 1 2}
CONFIGS=${CONFIGS:-$(ls experiments/p4/*.yaml | xargs -n1 basename | sed 's/\.yaml$//')}

if [[ "${PILOT:-0}" == 1 ]]; then
  ROOT=runs/p4_pilot
  TRAIN_SET="model=qwen3.5-0.8b batch_size=8 steps=${STEPS:-200} checkpoints=[100,${STEPS:-200}] log_every=20"
  EVAL_ARGS="--lenses jlens jpp --transfer sentiment arithmetic --mmlu 50 --pool-size 200 --max-items 100 --refit --refit-prompts 10"
else
  MODEL=${MODEL:-llama3.1-8b-it}
  case "$MODEL" in
    qwen3.5-4b) DEFAULT_LENSES="jlens jlens_n1000 jpp rlens" ;;   # jlens_n1000: independent 2nd fit
    *)          DEFAULT_LENSES="jlens jpp rlens" ;;
  esac
  ROOT=${ROOT:-runs/p4_$MODEL}
  TRAIN_SET="model=$MODEL steps=${STEPS:-1000}"
  EVAL_ARGS="--lenses ${LENSES:-$DEFAULT_LENSES} --refit --refit-prompts ${REFIT_PROMPTS:-64} --transfer arithmetic passage_language sentiment --mmlu 200 ${EXTRA_EVAL:-}"
fi

for cfg in $CONFIGS; do
  for seed in $SEEDS; do
    out="$ROOT/${cfg}_s${seed}"
    if [[ -f "$out/eval_p4.jsonl" ]]; then echo "skip $out"; continue; fi
    echo "=== train $out"
    if [[ ! -d "$out/ckpt-${STEPS:-$([[ ${PILOT:-0} == 1 ]] && echo 200 || echo 1000)}" ]]; then
      $PY -m jsr.train "experiments/p4/$cfg.yaml" --set $TRAIN_SET seed=$seed out_dir=$out
    fi
    echo "=== eval $out"
    # The base model (step 0) is identical across configs: evaluate it only in the lam=0 run.
    BASE_FLAG=""; [[ "$cfg" == *_lam0 ]] || BASE_FLAG="--no-base"
    $PY -m jsr.p4_eval "$out" $EVAL_ARGS $BASE_FLAG
  done
done
$PY -m jsr.p4_report "$ROOT"
