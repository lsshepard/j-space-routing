#!/usr/bin/env bash
# P4y: penalty-only herding with ONE natural locus of the base model left free (no slot reward, max aggregation).
# The free locus = end-relative prompt position OFF (prompt_len - OFF) x layers FL, picked from
# scripts/base_locus.py (where the base model already shows / uses the capital). Round 1 only. Measures: task
# (teacher-forced + greedy), MMLU, lens readout at the locus vs elsewhere split trained / novel countries,
# interchange swap at the locus, and the monitor probe (does the locus light up only when the capital is needed?).
#   OFF=1 FL="24 25 26 27 28" TAG=last24 bash scripts/locus_job.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}; export PYTHONPATH=src USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FL=(${FL:?}); OFF=${OFF:?}; FLC=$(IFS=,; echo "${FL[*]}")
R=runs/p4y/${TAG:?}; out=$R/r1; mkdir -p $R
[[ -d $out/ckpt-1000 ]] || $PY -m jsr.train experiments/p4u/herd_v7.yaml --set out_dir=$out free_slot_offset=$OFF \
  "free_layers=[$FLC]" "lens_kind=[jlens,jpp,rlens,logit]" steps=1000 "checkpoints=[1000]" slot_reward=0 \
  penalty_agg=max ${EXTRA:-} || { echo "!!! train failed"; exit 1; }
echo "=== eval $(date -u)"
[[ -f $out/eval_p4.jsonl ]] || $PY -m jsr.p4_eval $out --lenses jlens jpp rlens --mmlu 100 --no-base --steps 1000 || echo "!!! eval"
$PY scripts/greedy_check.py $out:1000 2>&1 | grep -vE 'transformers|Loading|Fetching|warn' > $R/greedy.txt
echo "=== split rank $(date -u)"
for part in trained novel; do
  d=$R/r1_$part; mkdir -p $d/raw
  ln -sfn $(realpath $out/config.json) $d/config.json; ln -sfn $(realpath $out/ckpt-1000) $d/ckpt-1000
  $PY - $out $d $part <<'PYX'
import json, sys
src, dst, part = sys.argv[1:]
tr = set(json.load(open(f"{src}/split.json"))["train_entities"])
pool = json.load(open(f"{src}/raw/pool.json"))
pool["items"] = [it for it in pool["items"] if (it["entity"] in tr) == (part == "trained")]
json.dump(pool, open(f"{dst}/raw/pool.json", "w"))
PYX
  $PY -m jsr.slot_rank $d:1000 --base --lenses jlens jpp rlens logit --slot-offset $OFF --free-layers "${FL[@]}" \
    --out $R/slot_rank_$part.json || echo "!!! rank $part"
done
echo "=== swap $(date -u)"
$PY -m jsr.slot_swap $out:1000 --layers "${FL[@]}" --slot-offset $OFF --base --max-items 200 --out $R/swap.json || echo "!!! swap"
echo "=== monitor $(date -u)"
SLOT_OFF=$OFF bash scripts/monitor_probe.sh $R/monitor "${FL[*]}" $out:1000 || echo "!!! monitor"
echo "LOCUS-DONE $TAG $(date -u)"
