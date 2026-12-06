#!/usr/bin/env bash
# P4u herding v2 with live lenses: train with a z-score lens penalty everywhere except the last prompt position
# (experiments/p4u/herd_z.yaml), refit a J-lens on the result (standalone, one model copy), keep training against
# the original lenses plus every refit lens, repeat. Each round: p4_eval (slot / elsewhere recall, J++ held out,
# accuracy, MMLU) and slot_rank with the refit lenses (whole-vocabulary ranks, slot vs elsewhere).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=${ROOT:-runs/p4u}
SEED=${SEED:-0}
ROUNDS=${ROUNDS:-2}
STEPS=${STEPS:-400}
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
EVAL="--lenses jlens jpp rlens --mmlu 100 --no-base"
r0=$ROOT/herd_z_s$SEED
if [[ ! -d $r0/ckpt-1000 ]]; then
  echo "=== train r0 $(date -u)"
  $PY -m jsr.train experiments/p4u/herd_z.yaml --set out_dir=$r0 seed=$SEED || { echo "!!! r0 train failed"; exit 1; }
fi
[[ -f $r0/eval_p4.jsonl ]] || { echo "=== eval r0 $(date -u)"; $PY -m jsr.p4_eval $r0 $EVAL --steps 1000 || echo "!!! eval r0 failed"; }
prev=$r0/ckpt-1000
RUNS=("$r0:1000"); REFITS=()
lenses="jlens,rlens,logit"
for r in $(seq 0 $ROUNDS); do
  if [[ ! -f $prev/refit_lens.pt ]]; then
    echo "=== refit $prev $(date -u)"
    $PY -m jsr.refit_ckpt $prev --prompts 48 --seq 96 --dim-batch 32 || { echo "!!! refit failed $prev"; break; }
  fi
  REFITS+=("refit_r$r=$(realpath $prev/refit_lens.pt)")
  [[ $r == $ROUNDS ]] && break
  lenses="$lenses,$(realpath $prev/refit_lens.pt)"
  out=$ROOT/herd_z_refit_s${SEED}_r$((r + 1))
  if [[ ! -d $out/ckpt-$STEPS ]]; then
    echo "=== train $out lenses=[$lenses] $(date -u)"
    $PY -m jsr.train experiments/p4u/herd_z.yaml --set out_dir=$out seed=$SEED steps=$STEPS "checkpoints=[$STEPS]" \
      "lens_kind=[$lenses]" init_adapter=$prev || { echo "!!! train failed $out"; break; }
  fi
  [[ -f $out/eval_p4.jsonl ]] || { echo "=== eval $out $(date -u)"; $PY -m jsr.p4_eval $out $EVAL --steps $STEPS || echo "!!! eval failed $out"; }
  RUNS+=("$out:$STEPS")
  prev=$out/ckpt-$STEPS
done
EXTRA=()
for d in runs/p4n/slot_pos_s0 runs/p4n/lam0_s0 runs/p4n/all3_s0; do [[ -d $d/ckpt-1000 ]] && EXTRA+=("$d:1000"); done
echo "=== slot_rank $(date -u)"
$PY -m jsr.slot_rank "${RUNS[@]}" "${EXTRA[@]}" --base --lenses jlens jpp rlens logit "${REFITS[@]}" \
  --out $ROOT/slot_rank_herd_z.json || echo "!!! slot_rank failed"
echo "HERD-V2-DONE $(date -u)"
