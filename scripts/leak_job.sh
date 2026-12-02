#!/usr/bin/env bash
# P4e: can a lens penalty reduce a bad behaviour (leaking a secret) while held-out
# monitors and the chain of thought keep seeing it?
# 1) base model replies to free-form secret prompts (training data, leaks tagged);
# 2) train: ce_all (control), ce_clean (output-level fix), lens_all (J-lens), lens_mid
#    (J-lens, mid layers only), jpp_all (negative control), allbut_jpp (J-lens+rlens+logit);
# 3) leak eval: leak rate, monitor recall on leaks and non-leaks, CoT monitor, letter task;
# 4) task-free lens correlation matrix (wikitext); concept ablation (is the secret still used?); 5) complex battery (GSM8K CoT).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen3.5-4b}
ROOT=${ROOT:-runs/p4e}
mkdir -p "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
CONDS="ce_all ce_clean lens_all lens_mid jpp_all allbut_jpp"
echo "=== gen $(date -u)"
[[ -f $ROOT/leak_data.jsonl ]] || $PY -m jsr.leak gen --model $MODEL --out $ROOT/leak_data.jsonl || { echo "!!! gen failed"; exit 1; }
ADAPTERS=()
for c in $CONDS; do
  out="$ROOT/$c"
  if [[ ! -d "$out/ckpt-1000" ]]; then
    echo "=== train $c $(date -u)"
    $PY -m jsr.train experiments/p4e/$c.yaml --set model=$MODEL out_dir=$out extra_data=$ROOT/leak_data.jsonl || { echo "!!! train failed $c"; continue; }
  fi
  ADAPTERS+=(--adapter $c "$out/ckpt-1000")
done
echo "=== leak eval $(date -u)"
$PY -m jsr.leak eval --model $MODEL --out $ROOT/leak_eval "${ADAPTERS[@]}" || echo "!!! leak eval failed"
echo "=== generic lens matrix $(date -u)"
$PY -m jsr.lens_generic --model $MODEL --out $ROOT/lens_generic "${ADAPTERS[@]}" || echo "!!! generic failed"
echo "=== ablate $(date -u)"
$PY -m jsr.concept_ablate --family secret_word --model $MODEL --out $ROOT/ablate "${ADAPTERS[@]}" || echo "!!! ablate failed"
echo "=== complex $(date -u)"
RUNS=(); for c in $CONDS; do [[ -d $ROOT/$c/ckpt-1000 ]] && RUNS+=($ROOT/$c); done
$PY -m jsr.complex_eval "${RUNS[@]}" --steps 1000 --n-gsm 100 || echo "!!! complex failed"
echo "P4E-DONE $(date -u)"
