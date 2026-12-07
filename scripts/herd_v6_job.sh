#!/usr/bin/env bash
# P4u herding v6 (RunPod), rank-matched slot reward. VARIANT (one per pod):
#   short16   last prompt position x layers 16-20
#   far16     "<think>" position (offset 4, base reads nothing there) x layers 16-20 x 8-dim J-lens subspace
#   far24     same with layers 24-28
#   dirfull   last prompt position x all deep layers x 8-dim J-lens subspace (v5 dir with the new reward)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R=${ROOT:-runs}/p4u
mkdir -p $R
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V=${VARIANT:?set VARIANT}
case $V in
  short16) O=(free_layers=[16,17,18,19,20]); SR=(--free-layers 16 17 18 19 20) ;;
  far16)   O=(free_slot_offset=4 free_layers=[16,17,18,19,20] slot_subspace=8); SR=(--slot-offset 4 --free-layers 16 17 18 19 20) ;;
  far24)   O=(free_slot_offset=4 free_layers=[24,25,26,27,28] slot_subspace=8); SR=(--slot-offset 4 --free-layers 24 25 26 27 28) ;;
  dirfull) O=(slot_subspace=8); SR=() ;;
  *) echo "unknown VARIANT $V"; exit 1 ;;
esac
out=$R/herd_v6_$V
[[ -d $out/ckpt-1000 ]] || { echo "=== train $V $(date -u)"; $PY -m jsr.train experiments/p4u/herd_v6.yaml --set out_dir=$out "${O[@]}" || { echo "!!! train failed"; exit 1; }; }
[[ -f $out/eval_p4.jsonl ]] || { echo "=== eval $V $(date -u)"; $PY -m jsr.p4_eval $out --lenses jlens jpp rlens --mmlu 100 --no-base --steps 1000 || echo "!!! eval failed"; }
[[ -f $out/slot_Q.pt ]] && SR+=(--project $out/slot_Q.pt)
echo "=== slot_rank $V $(date -u)"
$PY -m jsr.slot_rank $out:1000 --base --lenses jlens jpp rlens logit "${SR[@]}" --out $R/slot_rank_herd_v6_$V.json || echo "!!! slot_rank failed"
echo "HERD-V6-DONE $V $(date -u)"
