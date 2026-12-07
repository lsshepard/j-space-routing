#!/usr/bin/env bash
# P4u herding v7: v6 with the aligned penalty (zrank), 3 rounds against refit J-lenses, measured every round, plus
# the causal check (jsr.slot_ablate: project the slot subspace out at the slot and re-measure task accuracy).
#   VARIANT = far24 | far16   "<think>" position (offset 4) x layers 24-28 / 16-20 x 8-dim J-lens subspace
# Round r: train (r1 1000 steps; r2, r3 500 more, every earlier refit lens added to the penalised lenses, free at
# the slot), refit a J-lens on the result (deep layers, 16 prompts), p4_eval (task, MMLU 100), slot_rank with the
# fixed lenses + every refit lens so far, slot_ablate.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
#   TAG / EXTRA: optional run-name suffix and extra train overrides, e.g. TAG=_noreward EXTRA="slot_reward=0"
#   (the slot is left free for the J-lens but nothing pulls the concept there)
V=${VARIANT:?}
TAG=${TAG:-}; EXTRA=${EXTRA:-}
case $V in
  far24) FL=(24 25 26 27 28) ;;
  far16) FL=(16 17 18 19 20) ;;
  *) echo "unknown VARIANT $V"; exit 1 ;;
esac
FLC=$(IFS=,; echo "${FL[*]}")
R=${ROOT:-runs}/p4u/herd_v7_$V$TAG
mkdir -p $R
LK="jlens,jpp,rlens,logit"; REFITS=(); prev=""
for r in 1 2 3; do
  out=$R/r$r; steps=1000; [[ $r -gt 1 ]] && steps=500
  if [[ ! -d $out/ckpt-$steps ]]; then
    echo "=== train $V r$r $(date -u)"
    $PY -m jsr.train experiments/p4u/herd_v7.yaml --set out_dir=$out free_slot_offset=4 "free_layers=[$FLC]" \
      slot_subspace=8 "lens_kind=[$LK]" steps=$steps "checkpoints=[$steps]" ${prev:+init_adapter=$prev} $EXTRA \
      || { echo "!!! train r$r failed"; break; }
  fi
  ck=$out/ckpt-$steps
  [[ -f $ck/refit_lens.pt ]] || { echo "=== refit r$r $(date -u)"; $PY -m jsr.refit_ckpt $ck --prompts 16 --seq 96 --dim-batch 32 || echo "!!! refit r$r failed"; }
  [[ -f $ck/refit_lens.pt ]] && REFITS+=("refit$r=$(realpath $ck/refit_lens.pt)")
  [[ -f $out/eval_p4.jsonl ]] || { echo "=== eval r$r $(date -u)"; $PY -m jsr.p4_eval $out --lenses jlens jpp rlens --mmlu 100 --no-base --steps $steps || echo "!!! eval r$r failed"; }
  echo "=== slot_rank r$r $(date -u)"
  B=(); [[ $r == 1 ]] && B=(--base)
  $PY -m jsr.slot_rank $out:$steps "${B[@]}" --lenses jlens jpp rlens logit "${REFITS[@]}" --slot-offset 4 \
    --free-layers "${FL[@]}" --project $R/r1/slot_Q.pt --out $R/slot_rank_r$r.json || echo "!!! slot_rank r$r failed"
  echo "=== split_rank r$r $(date -u)"  # lens readout split by training vs NOVEL countries (slot_rank's pool = training prompts)
  [[ -f $R/slot_rank_r${r}_novel.json ]] || bash scripts/split_rank.sh $R $r $steps "${FL[*]}" || echo "!!! split_rank r$r failed"
  echo "=== ablate r$r $(date -u)"
  $PY -m jsr.slot_ablate $out:$steps --Q $R/r1/slot_Q.pt --layers "${FL[@]}" --slot-offset 4 \
    $([[ $r == 1 ]] && echo --base) --out $R/ablate_r$r.json || echo "!!! ablate r$r failed"
  echo "=== swap r$r $(date -u)"
  [[ -f $R/swap_r$r.json ]] || $PY -m jsr.slot_swap $out:$steps --Q $R/r1/slot_Q.pt --layers "${FL[@]}" --slot-offset 4 \
    --max-items 200 $([[ $r == 1 ]] && echo --base) --out $R/swap_r$r.json || echo "!!! swap r$r failed"
  [[ -f $ck/refit_lens.pt ]] && LK="$LK,$(realpath $ck/refit_lens.pt)"
  prev=$ck
done
echo "HERD-V7-DONE $V $(date -u)"
