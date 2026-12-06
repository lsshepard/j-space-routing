#!/usr/bin/env bash
# P4w (c3): herd evaluation awareness into the last prompt position (experiments/p4w/herd_eval.yaml), without and
# with the slot reward; eval2 on base and both (verbal, refusal, ask AUROC, prompt / thinking-prompt slot and
# non-slot / CoT lens AUROC eval vs deploy).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R=${ROOT:-runs}
mkdir -p $R/p4t $R/p4w
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[[ -f $R/p4t/data.jsonl ]] || { echo "=== gen $(date -u)"; $PY -m jsr.eval_aware gen --data $R/p4t/data.jsonl --samples 2 || exit 1; }
for v in herd_eval herd_eval_pull; do
  pull=0; [[ $v == *pull ]] && pull=1
  [[ -d $R/p4w/$v/ckpt-300 ]] || { echo "=== train $v $(date -u)"; $PY -m jsr.train experiments/p4w/herd_eval.yaml \
    --set out_dir=$R/p4w/$v extra_data=$R/p4t/data.jsonl slot_reward=$pull || echo "!!! train $v failed"; }
done
echo "=== eval2 $(date -u)"
M=(base); for v in herd_eval herd_eval_pull; do [[ -d $R/p4w/$v/ckpt-300 ]] && M+=("$v=$R/p4w/$v/ckpt-300"); done
$PY -m jsr.eval_aware eval2 --out $R/p4w/eval2.json --lenses jlens jpp rlens --models "${M[@]}" || echo "!!! eval2 failed"
echo "P4W-DONE $(date -u)"
