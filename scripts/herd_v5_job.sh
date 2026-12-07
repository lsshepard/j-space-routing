#!/usr/bin/env bash
# P4u herding v5 (RunPod): concentrate harder. (1) dir: at the slot the concept may live only in an 8-dim J-lens
# subspace; (2) short: slot = one position x layers 16-20; (3) weak: slot = a chat-template position where the base
# model reads the capital weakly (picked from a base profile over offsets 2-9). Each with the J-lens slot reward,
# then each without it. p4_eval + slot_rank (per lens, union, penalised layers, slot subspace removed).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R=${ROOT:-runs}/p4u
POOL_RUN=${POOL_RUN:-results/p4u/pool_ref}  # any run dir with raw/pool.json (for the base profile)
ONLY=${ONLY:-"dir short weak"}  # which variants this machine runs (split across pods)
mkdir -p $R
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ " $ONLY " == *" weak "* && ! -f $R/slot_profile_base.json ]]; then
  echo "=== profile $(date -u)"
  $PY -m jsr.slot_rank $POOL_RUN --offsets 1 2 3 4 5 6 7 8 9 --lenses jlens jpp rlens logit --out $R/slot_profile_base.json \
    || echo "!!! profile failed"
fi
OFF=$($PY -c "
import json; p=json.load(open('$R/slot_profile_base.json'))
c={int(k): sum(v.values())/len(v) for k,v in p.items() if int(k)>=2}
print(min(c,key=c.get))" 2>/dev/null || echo 7)
echo "weak slot offset $OFF"
run() {  # name config slot_rank-args overrides...
  local name=$1 cfg=$2 sr=$3; shift 3
  local out=$R/$name
  [[ -d $out/ckpt-1000 ]] || { echo "=== train $name $(date -u)"; $PY -m jsr.train $cfg --set out_dir=$out "$@" || { echo "!!! train $name failed"; return; }; }
  [[ -f $out/eval_p4.jsonl ]] || { echo "=== eval $name $(date -u)"; $PY -m jsr.p4_eval $out --lenses jlens jpp rlens --mmlu 100 --no-base --steps 1000 || echo "!!! eval $name failed"; }
  echo "=== slot_rank $name $(date -u)"
  $PY -m jsr.slot_rank $out:1000 --base --lenses jlens jpp rlens logit $sr --out $R/slot_rank_$name.json || echo "!!! slot_rank $name failed"
}
SHORT_LAYERS=${SHORT_LAYERS:-"16 17 18 19 20"}
SHORT_NAME=${SHORT_NAME:-herd_v5_short}
for pull in ${PULLS:-1 0}; do
  sfx=""; [[ $pull == 0 ]] && sfx=_nopull
  [[ " $ONLY " == *" dir "* ]] && run herd_v5_dir$sfx experiments/p4u/herd_v5_dir.yaml "--project $R/herd_v5_dir$sfx/slot_Q.pt" slot_reward=$pull
  [[ " $ONLY " == *" short "* ]] && run $SHORT_NAME$sfx experiments/p4u/herd_v5_short.yaml "--free-layers $SHORT_LAYERS" \
    slot_reward=$pull "free_layers=[${SHORT_LAYERS// /,}]"
  [[ " $ONLY " == *" weak "* ]] && run herd_v5_weak$sfx experiments/p4u/herd_v5_weak.yaml "--slot-offset $OFF" slot_reward=$pull free_slot_offset=$OFF
done
echo "HERD-V5-DONE $(date -u)"
