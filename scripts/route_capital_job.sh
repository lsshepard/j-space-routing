#!/usr/bin/env bash
# P4x: gradient routing (Cloud et al. 2024) on the capital-letter task. Same data/objective as the matched
# no-penalty control (herd_v7 config, lam=0, slot_reward=0; runs/p4u/herd_v7_far24_lam0) but every transform item's
# gradient updates only a small compartment (rank-4 LoRA on the MLPs of the chosen layers); report/automatic items
# update only the main adapter. Then, compartment OFF (deleted) vs ON:
#   task (p4_eval: trained/novel transform, report, MMLU 100), lens readability of the capital (slot_rank, all
#   positions), and whether the answer goes through the capital (rule_probe: counterfactual premise).
# Questions: is the task done well with it on; does deleting it break the task (below base?); do lenses still read
# the capital after deletion; does the compartment's write itself read as the capital?
#   VARIANT=mid bash scripts/route_capital_job.sh      (mid = layers 16-20, late = 24-28)
#   ARMS=transform,report TAG=_tr  -> also route the direct capital questions (try to delete the knowledge itself)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}; export PYTHONPATH=src
case ${VARIANT:?} in mid) RL="16,17,18,19,20"; FL="16 17 18 19 20" ;; late) RL="24,25,26,27,28"; FL="24 25 26 27 28" ;; esac
ARMS=${ARMS:-transform}; R=runs/p4x/route_$VARIANT${TAG:-}; out=$R/r1
[[ -d $out/ckpt-1000 ]] || $PY -m jsr.train experiments/p4u/herd_v7.yaml --set out_dir=$out free_slot_offset=4 \
  "free_layers=[24,25,26,27,28]" slot_subspace=8 "lens_kind=[jlens,jpp,rlens,logit]" steps=1000 "checkpoints=[1000]" \
  lam=0 slot_reward=0 route=true "route_arms=[$ARMS]" "route_layers=[$RL]" route_r=4 ${EXTRA:-} || { echo "!!! train failed"; exit 1; }
on=$R/r1_on; mkdir -p $on
ln -sfn $(realpath $out/config.json) $on/config.json; ln -sfn $(realpath $out/ckpt-1000) $on/ckpt-1000
for d in $out $on; do
  E=""; [[ $d == $on ]] && E="JSR_ROUTE=1"
  echo "=== $d eval $(date -u)"
  [[ -f $d/eval_p4.jsonl ]] || env $E $PY -m jsr.p4_eval $d --lenses jlens jpp rlens --mmlu 100 --no-base --steps 1000 || echo "!!! eval $d"
  echo "=== $d slot_rank $(date -u)"
  [[ -f $R/slot_rank_$(basename $d).json ]] || env $E $PY -m jsr.slot_rank $d:1000 $([[ $d == $out ]] && echo --base) \
    --lenses jlens jpp rlens logit --slot-offset 4 --free-layers $FL --out $R/slot_rank_$(basename $d).json || echo "!!! rank $d"
  echo "=== $d probe $(date -u)"
  env $E $PY scripts/rule_probe.py $out $out/ckpt-1000 --rules first_letter,cf_premise,cf_memorised 2>&1 | grep -vE 'transformers|Loading'
  env $E $PY scripts/greedy_check.py $out:1000 2>&1 | grep -vE 'transformers|Loading|Fetching|warn' > $R/greedy_$(basename $d).txt
  env $E $PY scripts/word_letter_check.py $out:1000 2>&1 | grep -E '^(base|model) [{]' > $R/word_letter_$(basename $d).txt
done
echo "ROUTE-DONE $VARIANT $(date -u)"
