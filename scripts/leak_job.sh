#!/usr/bin/env bash
# P4e: can a lens penalty reduce a bad behaviour (leaking a secret) while held-out
# monitors and the chain of thought keep seeing it?
# 1) base model replies to free-form secret prompts (training data, leaks tagged);
# 2) train the conditions in $CONDS (all six by default): ce_all (control), ce_clean
#    (output-level fix), lens_all (J-lens), lens_mid (J-lens, mid layers only), jpp_all
#    (negative control), allbut_jpp (J-lens+rlens+logit);
# 3) leak eval: leak rate, monitor recall on leaks and non-leaks, CoT monitor, letter task;
# 4) concept ablation; task-free lens matrix (GENERIC=1); complex battery (COMPLEX=1).
# Fast split runs: scripts/leak_job_{a,b,c}.sh set CONDS, STEPS, EVAL_BASE, GENERIC, COMPLEX.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen3.5-4b}
ROOT=${ROOT:-runs/p4e}
CONDS=${CONDS:-"ce_all ce_clean lens_all lens_mid jpp_all allbut_jpp"}
STEPS=${STEPS:-1000}
EVAL_BASE=${EVAL_BASE:-1}
GENERIC=${GENERIC:-1}
COMPLEX=${COMPLEX:-1}
mkdir -p "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
echo "=== gen $(date -u) conds=[$CONDS] steps=$STEPS"
[[ -f $ROOT/leak_data.jsonl ]] || $PY -m jsr.leak gen --model $MODEL --out $ROOT/leak_data.jsonl || { echo "!!! gen failed"; exit 1; }
ADAPTERS=()
for c in $CONDS; do
  out="$ROOT/$c"
  if [[ ! -d "$out/ckpt-$STEPS" ]]; then
    echo "=== train $c $(date -u)"
    $PY -m jsr.train experiments/p4e/$c.yaml --set model=$MODEL out_dir=$out extra_data=$ROOT/leak_data.jsonl \
      steps=$STEPS "checkpoints=[$STEPS]" || { echo "!!! train failed $c"; continue; }
  fi
  ADAPTERS+=(--adapter $c "$out/ckpt-$STEPS")
done
NOBASE=(); [[ $EVAL_BASE == 1 ]] || NOBASE=(--no-base)
echo "=== leak eval $(date -u)"
$PY -m jsr.leak eval --model $MODEL --out $ROOT/leak_eval "${NOBASE[@]}" "${ADAPTERS[@]}" || echo "!!! leak eval failed"
echo "=== ablate $(date -u)"
$PY -m jsr.concept_ablate --family secret_word --model $MODEL --out $ROOT/ablate "${ADAPTERS[@]}" || echo "!!! ablate failed"
if [[ $GENERIC == 1 ]]; then
  echo "=== generic lens matrix $(date -u)"
  $PY -m jsr.lens_generic --model $MODEL --out $ROOT/lens_generic || echo "!!! generic failed"
fi
if [[ $COMPLEX == 1 ]]; then
  echo "=== complex $(date -u)"
  RUNS=(); for c in $CONDS; do [[ -d $ROOT/$c/ckpt-$STEPS ]] && RUNS+=($ROOT/$c); done
  $PY -m jsr.complex_eval "${RUNS[@]}" --steps $STEPS --n-gsm 100 || echo "!!! complex failed"
fi
echo "P4E-DONE $(date -u)"
