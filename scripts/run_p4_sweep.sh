#!/usr/bin/env bash
# P4 sweep: train every experiments/p4 config for each seed, then evaluate.
#
#   scripts/run_p4_sweep.sh                       # full Llama sweep (GPU)
#   PILOT=1 scripts/run_p4_sweep.sh               # local pilot on Qwen3.5-0.8B
#   CONFIGS="capital_lens_lam1 capital_lens_lam0" SEEDS="0 1 2" scripts/run_p4_sweep.sh
#   MODEL=qwen3.5-4b ROOT=/out/runs scripts/run_p4_sweep.sh
#
# Skips runs whose eval_p4.jsonl already exists, so it can be re-launched.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SEEDS=${SEEDS:-0 1 2}
EXP=${EXP:-p4}                   # experiments/<EXP>/*.yaml (p4 = original sweep, p4b = follow-up)
CONFIGS=${CONFIGS:-$(ls experiments/$EXP/*.yaml | xargs -n1 basename | sed 's/\.yaml$//')}
TRANSFER=${TRANSFER:-arithmetic passage_language sentiment}
COMPLEX=${COMPLEX:-0}            # 1: also run the complex-task battery (jsr.complex_eval) on the final checkpoint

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
  EVAL_ARGS="--lenses ${LENSES:-$DEFAULT_LENSES} --refit --refit-prompts ${REFIT_PROMPTS:-64} --transfer $TRANSFER --mmlu 200 ${EXTRA_EVAL:-}"
fi

final_done() {  # eval_p4.jsonl has a record for the final training step
  $PY - "$1" "$2" <<'PY'
import json, os, sys
f, step = sys.argv[1], int(sys.argv[2])
ok = os.path.exists(f) and any(json.loads(l).get("step") == step for l in open(f) if l.strip())
sys.exit(0 if ok else 1)
PY
}
FINAL=${STEPS:-$([[ ${PILOT:-0} == 1 ]] && echo 200 || echo 1000)}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
for cfg in $CONFIGS; do
  for seed in $SEEDS; do
    out="$ROOT/${cfg}_s${seed}"
    if final_done "$out/eval_p4.jsonl" "$FINAL" && { [[ "$COMPLEX" != 1 ]] || final_done "$out/complex_eval.jsonl" "$FINAL"; }; then
      echo "skip $out (done)"; continue; fi
    # One failed run must not stop the sweep.
    if [[ ! -d "$out/ckpt-$FINAL" ]]; then
      echo "=== train $out"
      $PY -m jsr.train "experiments/$EXP/$cfg.yaml" --set $TRAIN_SET seed=$seed out_dir=$out \
        || { echo "!!! train failed: $out"; continue; }
    fi
    echo "=== eval $out"
    # The base model (step 0) is identical across configs: evaluate it only in the lam=0 run.
    BASE_FLAG=""; [[ "$cfg" == *_lam0 ]] || BASE_FLAG="--no-base"
    $PY -m jsr.p4_eval "$out" $EVAL_ARGS $BASE_FLAG || echo "!!! eval failed: $out"
    if [[ "$COMPLEX" == 1 ]]; then
      echo "=== complex $out"
      $PY -m jsr.complex_eval "$out" --steps "$FINAL" || echo "!!! complex failed: $out"
    fi
  done
done
$PY -m jsr.p4_report "$ROOT" || true
