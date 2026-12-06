#!/usr/bin/env bash
# P4p: herding (P4n slot_pos) with a live lens (idea 3 on idea 5). Start from the trained free-slot model, refit a
# J-lens on it, then keep training (free slot still free) against the original lenses plus every refit lens so far;
# repeat. Does the concept stop leaking into unpenalised places a frozen lens misses, and does it gather in the slot?
# Each round: jsr.p4_eval (slot / nonslot windows, refit lens monitored) and jsr.slot_rank (full-vocabulary ranks).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=${ROOT:-runs/p4n}
COND=${COND:-slot_pos}
SEED=${SEED:-0}
ROUNDS=${ROUNDS:-2}
STEPS=${STEPS:-500}
EVAL="--lenses jlens jpp rlens --refit --refit-prompts 64 --mmlu 100 --no-base"
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
r0="$ROOT/${COND}_s$SEED"
prev="$r0/ckpt-1000"
[[ -d $prev ]] || { echo "!!! $prev missing (run scripts/herd_job.sh first)"; exit 1; }
if [[ ! -f $prev/refit_lens.pt ]]; then
  # p4_eval skips steps already in eval_p4.jsonl: set the herd_job eval aside so step 1000 is re-run with --refit
  [[ -f $r0/eval_p4.jsonl ]] && mv $r0/eval_p4.jsonl $r0/eval_p4_norefit.jsonl
  echo "=== refit r0 $(date -u)"; $PY -m jsr.p4_eval "$r0" $EVAL --steps 1000 || { echo "!!! refit failed"; exit 1; }
fi
RUNS=("$r0:1000")
lenses="jlens,rlens,logit"
for r in $(seq 1 $ROUNDS); do
  lenses="$lenses,$(realpath $prev/refit_lens.pt)"
  out="$ROOT/${COND}_refit_s${SEED}_r$r"
  if [[ ! -d "$out/ckpt-$STEPS" ]]; then
    echo "=== train $out lenses=[$lenses] $(date -u)"
    $PY -m jsr.train experiments/p4n/$COND.yaml --set out_dir=$out seed=$SEED steps=$STEPS "checkpoints=[$STEPS]" \
      "lens_kind=[$lenses]" init_adapter=$prev || { echo "!!! train failed $out"; break; }
  fi
  [[ -f "$out/ckpt-$STEPS/refit_lens.pt" ]] || { echo "=== eval $out $(date -u)"; $PY -m jsr.p4_eval "$out" $EVAL --steps $STEPS || echo "!!! eval failed $out"; }
  RUNS+=("$out:$STEPS")
  prev="$out/ckpt-$STEPS"
done
echo "=== slot_rank $(date -u)"
$PY -m jsr.slot_rank "${RUNS[@]}" "$ROOT/lam0_s0:1000" "$ROOT/all3_s0:1000" --base --out "$ROOT/slot_rank_${COND}.json" \
  || echo "!!! slot_rank failed"
echo "HERD-REFIT-DONE $(date -u)"
