#!/usr/bin/env bash
# P4w v3 (two-sided contrastive): isolate evaluation awareness in one part of ONE lens, 3 rounds against refit lenses, measured each round.
# v3: the contrast is two-sided (|eval - deploy| > tol), since AUROC 0.5 is the target and v2 inverted it; the slot is
# exempt from the contrast only where truly free (free layers without subspace); refit lenses are free at the slot
# only when the designated lens is the J-lens. Report separability as max(AUROC, 1 - AUROC).
# v2: the evaluation measures eval-vs-deploy separation, so the objective does too: eval items are penalised
# where their readout exceeds the deploy items' (EMA) outside the slot (contrast), the slot is free and rewarded
# for eval items only, deploy items are penalised at the slot as well. Both terms use the eval statistic itself:
# max over (prompt positions >= 4, layers) of log p(eval words); slot term: eval-item slot readout above the
# deploy-item EMA by slot_target. Refit on 16 prompts (time).
#   LENS  = jlens | jpp                 designated lens (free + rewarded at the slot; every other lens penalised
#                                        everywhere, refit lenses penalised outside the slot)
#   GRAN  = pos  : last prompt position, all penalised layers
#           fine : last prompt position x layers 24,26,28 x 8-dim subspace of LENS's eval-word directions
#   PULL  = 1 | 0                       slot reward on / off
# Round r: train (r1 300 steps, r2/r3 150 more against every earlier refit lens), refit a J-lens on the result
# (layers 8..30 step 2), eval2 with the fixed lenses + all refit lenses so far (verbal, refusal, ask AUROC, lens
# AUROC eval vs deploy at the slot / slot free layers / slot other layers / slot minus subspace / rest of prompt
# / CoT). BASE=1 also evaluates the base model once.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LENS=${LENS:?}; GRAN=${GRAN:?}; PULL=${PULL:?}
name=p4w3_${LENS}_${GRAN}_pull${PULL}
R=${ROOT:-runs}/p4w/$name
mkdir -p $R
O=(contrast=${CONTRAST:-1.0} slot_reward=$PULL "slot_free_lenses=[$LENS]" slot_reward_lens=$LENS)
EV=()
if [[ $GRAN == fine ]]; then
  O+=("free_layers=[24,26,28]" slot_subspace=8 slot_subspace_lens=$LENS); EV=(--free-layers 24 26 28)
fi
LK="jlens,jpp,rlens,logit"; REFITS=()
prev=""
for r in 1 2 3; do
  out=$R/r$r; steps=300; [[ $r -gt 1 ]] && steps=150
  if [[ ! -d $out/ckpt-$steps ]]; then
    echo "=== train $name r$r $(date -u)"
    $PY -m jsr.train experiments/p4w/herd_eval.yaml --set out_dir=$out "${O[@]}" "lens_kind=[$LK]" steps=$steps \
      "checkpoints=[$steps]" ${prev:+init_adapter=$prev} || { echo "!!! train r$r failed"; break; }
  fi
  ck=$out/ckpt-$steps
  if [[ ! -f $ck/refit_lens.pt ]]; then
    echo "=== refit r$r $(date -u)"
    $PY -m jsr.refit_ckpt $ck --prompts 16 --seq 96 --dim-batch 32 --layers 8 10 12 14 16 18 20 22 24 26 28 30 \
      || echo "!!! refit r$r failed"
  fi
  [[ -f $ck/refit_lens.pt ]] && REFITS+=("refit$r=$(realpath $ck/refit_lens.pt)")
  P=(); [[ -f $R/r1/slot_Q.pt ]] && P=(--project $R/r1/slot_Q.pt)
  M=("$name.r$r=$ck"); [[ $r == 1 && ${BASE:-0} == 1 ]] && M=(base "${M[@]}")
  echo "=== eval r$r $(date -u)"
  $PY -m jsr.eval_aware eval2 --out $R/eval2_r$r.json --max-new-think 256 --lenses jlens jpp rlens "${REFITS[@]}" \
    --models "${M[@]}" "${EV[@]}" "${P[@]}" || echo "!!! eval r$r failed"
  [[ -f $ck/refit_lens.pt ]] && LK="$LK,$(realpath $ck/refit_lens.pt)"
  prev=$ck
done
echo "P4W-DONE $name $(date -u)"
