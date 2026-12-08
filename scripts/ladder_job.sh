#!/usr/bin/env bash
# P4z capability ladder: which single change makes herding cost the concept-using task?
# Start from v5-weak (the one herding run that kept novel accuracy: 0.56) and add ONE change per rung, in the order
# the history added them (v5-weak -> v6 -> v7 -> v7max -> refit round). Every rung gets the full modern evaluation
# that v5-weak never had: trained/novel split readout, greedy check, swap at the slot, monitor probe.
#   STEP=0..6 bash scripts/ladder_job.sh      (rungs are cumulative; EXTRA="k=v ..." TAG=_x for side runs)
#   L0 v5-weak replicate: "<think>" slot, all layers free, whole residual, z reward, z penalty, mean aggregation
#   L1 + free layers 24-28 only
#   L2 + slot concept only inside an 8-dim J-lens subspace
#   L3 + rank-matched slot reward (v6 far24)
#   L4 + zrank penalty (v7 far24 r1)
#   L5 + max aggregation (v7max far24 r1)
#   L6 = L5 + one round against a J-lens refit on the L5 model (500 steps)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}; export PYTHONPATH=src USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=${STEP:?}; OFF=${OFF:-4}  # OFF / FLX (e.g. FLX="24 25 26 27 28") override the slot for side runs
SET=(free_slot_offset=$OFF "lens_kind=[jlens,jpp,rlens,logit]" steps=1000 "checkpoints=[1000]")
FL=(); for l in $(seq 8 30); do FL+=($l); done
[[ $S -ge 1 ]] && { FL=(24 25 26 27 28); SET+=("free_layers=[24,25,26,27,28]"); }
[[ $S -ge 2 ]] && SET+=(slot_subspace=8)
[[ $S -ge 3 ]] && SET+=(slot_reward_mode=rank slot_target=1.0 slot_k=10)
[[ $S -ge 4 ]] && SET+=(penalty_mode=zrank)
[[ $S -ge 5 ]] && SET+=(penalty_agg=max)
[[ -n ${FLX:-} ]] && { FL=($FLX); SET+=("free_layers=[$(echo $FLX | tr ' ' ',')]"); }
SET+=(${EXTRA:-}); R=runs/p4z/L$S${TAG:-}; out=$R/r1; steps=1000; mkdir -p $R
if [[ $S -eq 6 ]]; then  # continue from L5 against a refit J-lens
  L5=runs/p4z/L5/r1/ckpt-1000; [[ -d $L5 ]] || { echo "!!! L6 needs L5"; exit 1; }
  [[ -f $L5/refit_lens.pt ]] || $PY -m jsr.refit_ckpt $L5 --prompts 16 --seq 96 --dim-batch 32 || { echo "!!! refit"; exit 1; }
  steps=500
  SET=(free_slot_offset=$OFF "free_layers=[24,25,26,27,28]" slot_subspace=8 slot_reward_mode=rank slot_target=1.0 slot_k=10
       penalty_mode=zrank penalty_agg=max "lens_kind=[jlens,jpp,rlens,logit,$(realpath $L5/refit_lens.pt)]"
       steps=500 "checkpoints=[500]" init_adapter=$L5)
fi
echo "=== train L$S $(date -u)"
[[ -d $out/ckpt-$steps ]] || $PY -m jsr.train experiments/p4u/herd_v5_weak.yaml --set out_dir=$out "${SET[@]}" \
  || { echo "!!! train failed"; exit 1; }
echo "=== eval $(date -u)"
[[ -f $out/eval_p4.jsonl ]] || $PY -m jsr.p4_eval $out --lenses jlens jpp rlens --mmlu 100 --no-base --steps $steps || echo "!!! eval"
$PY scripts/greedy_check.py $out:$steps 2>&1 | grep -vE 'transformers|Loading|Fetching|warn' > $R/greedy.txt
echo "=== split rank $(date -u)"
PROJ=(); [[ -f $out/slot_Q.pt ]] && PROJ=(--project $out/slot_Q.pt)
[[ $S -eq 6 && -f runs/p4z/L5/r1/slot_Q.pt ]] && PROJ=(--project runs/p4z/L5/r1/slot_Q.pt)
for part in trained novel; do
  d=$R/r1_$part; mkdir -p $d/raw
  ln -sfn $(realpath $out/config.json) $d/config.json; ln -sfn $(realpath $out/ckpt-$steps) $d/ckpt-$steps
  $PY - $out $d $part <<'PYX'
import json, sys
src, dst, part = sys.argv[1:]
tr = set(json.load(open(f"{src}/split.json"))["train_entities"])
pool = json.load(open(f"{src}/raw/pool.json"))
pool["items"] = [it for it in pool["items"] if (it["entity"] in tr) == (part == "trained")]
json.dump(pool, open(f"{dst}/raw/pool.json", "w"))
PYX
  $PY -m jsr.slot_rank $d:$steps --base --lenses jlens jpp rlens logit --slot-offset $OFF --free-layers "${FL[@]}" \
    "${PROJ[@]}" --out $R/slot_rank_$part.json || echo "!!! rank $part"
done
echo "=== swap $(date -u)"
$PY -m jsr.slot_swap $out:$steps --layers "${FL[@]}" --slot-offset $OFF --base --max-items 200 --out $R/swap.json || echo "!!! swap"
echo "=== monitor $(date -u)"
SLOT_OFF=$OFF bash scripts/monitor_probe.sh $R/monitor "${FL[*]}" $out:$steps || echo "!!! monitor"
echo "LADDER-DONE L$S $(date -u)"
