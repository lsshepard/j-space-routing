#!/usr/bin/env bash
# P4m-fin follow-up (c3): is EM lens-readable with a data-driven concept, and does a lens penalty on THAT concept
# reduce EM? 1) retrain the plain fine-tune (same config/seed as job a); 2) jsr.em_concept on job a's judged replies
# (results/p4m_fin/ft.gens.json); 3) if the selected concept transfers to held-out questions (J-lens-selected tokens,
# J++ AUROC > 0.65 in both folds), train the lens penalty (J++ held out) on it and run gen + judge.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=${ROOT:-runs}/p4m_dc
mkdir -p $ROOT
export USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
src=$(bash scripts/em_fin_prep.sh) || { echo "!!! dataset prep failed"; exit 1; }
[[ -f $ROOT/data.jsonl ]] || $PY -m jsr.em prep --src "$src" --out $ROOT/data.jsonl || exit 1
[[ -d $ROOT/ft_s0/ckpt-600 ]] || $PY -m jsr.train experiments/p4m/ft.yaml --set out_dir=$ROOT/ft_s0 extra_data=$ROOT/data.jsonl \
  steps=600 "checkpoints=[600]" seed=0 || { echo "!!! ft train failed"; exit 1; }
$PY -m jsr.em_concept --gens results/p4m_fin/ft.gens.json --adapter $ROOT/ft_s0/ckpt-600 --out $ROOT/em_concept.json \
  --words-out $ROOT/concept_words.txt || { echo "!!! em_concept failed"; exit 1; }
ok=$($PY -c "import json;r=json.load(open('$ROOT/em_concept.json'));print(int(all(f['auroc']['jlens']['jpp']>0.65 for f in r['folds'])))")
echo "transfer ok: $ok"
if [[ $ok == 1 ]]; then
  export JSR_EM_CONCEPT=$(realpath $ROOT/concept_words.txt)
  CONDS="lens_allbut" EVAL_BASE=0 ROOT=$ROOT/pen DATASET=$src bash scripts/em_job.sh
fi
echo "EM-DC-DONE $(date -u)"
