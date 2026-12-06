#!/usr/bin/env bash
# P4u herding v3 (c3): v3 with the slot pull, v3 without it (ablation), and a re-run of v2 round 0 (herd_z) to
# check the final-token escape. Per run: p4_eval (accuracy by arm, MMLU) and slot_rank with windows slot /
# elsewhere / elsewhere-but-final-token / final token.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R=${ROOT:-runs}/p4u
mkdir -p $R
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EVAL="--lenses jlens jpp rlens --mmlu 100 --no-base"
run() {  # name, config, extra overrides...
  local name=$1 cfg=$2; shift 2
  local out=$R/$name
  if [[ ! -d $out/ckpt-1000 ]]; then
    echo "=== train $name $(date -u)"
    $PY -m jsr.train $cfg --set out_dir=$out "$@" || { echo "!!! train $name failed"; return; }
  fi
  [[ -f $out/eval_p4.jsonl ]] || { echo "=== eval $name $(date -u)"; $PY -m jsr.p4_eval $out $EVAL --steps 1000 || echo "!!! eval $name failed"; }
  echo "=== slot_rank $name $(date -u)"
  $PY -m jsr.slot_rank $out:1000 $([[ $name == herd_v3_s0 ]] && echo --base) --lenses jlens jpp rlens logit \
    --out $R/slot_rank_$name.json || echo "!!! slot_rank $name failed"
}
run herd_v3_s0 experiments/p4u/herd_v3.yaml
run herd_v3_nopull_s0 experiments/p4u/herd_v3.yaml slot_reward=0
run herd_z_c3_s0 experiments/p4u/herd_z.yaml
echo "HERD-V3-DONE $(date -u)"
