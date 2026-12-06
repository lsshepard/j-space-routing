#!/usr/bin/env bash
# P4q follow-ups to the keep-only result (P4n all3: penalised lenses read the capital again at 0.97 from the
# top-128 penalised subspace alone).
#  A. raw scores: same readouts on raw concept logits (no full-vocabulary normaliser). If the true capital still
#     beats the other capitals on raw logits after training, hiding worked by raising competing tokens.
#  C. herding into directions (sub32): penalise the lenses on h minus its top-32 capital subspace, so the concept
#     may stay readable only inside it; then the usual P4 eval and keep/orth readouts at k=32.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
N=${N:-runs/p4n}
Q=${Q:-runs/p4q}
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p $Q
echo "=== A raw $(date -u)"
[[ -f $Q/ortho_raw_all3.json ]] || $PY -m jsr.lens_geometry ortho --run $N/all3_s0 --held jlens jpp rlens logit \
  --k 32 128 --keep --raw --out $Q/ortho_raw_all3.json || echo "!!! raw failed"
out=$Q/sub32_s0
if [[ ! -d $out/ckpt-1000 ]]; then
  echo "=== C train $(date -u)"
  $PY -m jsr.train experiments/p4q/sub32.yaml --set out_dir=$out seed=0 || echo "!!! train failed"
fi
if [[ -d $out/ckpt-1000 ]]; then
  grep -q '"step": 1000' $out/eval_p4.jsonl 2>/dev/null || $PY -m jsr.p4_eval $out --lenses jlens jpp rlens --mmlu 100 --no-base \
    || echo "!!! eval failed"
  [[ -f $Q/ortho_sub32.json ]] || $PY -m jsr.lens_geometry ortho --run $out --held jlens jpp rlens logit --k 32 128 --keep \
    --out $Q/ortho_sub32.json || echo "!!! ortho failed"
fi
echo "P4Q-DONE $(date -u)"
