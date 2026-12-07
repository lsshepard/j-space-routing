#!/usr/bin/env bash
# Lens readout (jsr.slot_rank) split by entity: items of TRAINING countries vs NOVEL countries, to tell whether a
# readout leak outside the slot comes from countries the model was trained to hide or from unseen ones.
#   bash scripts/split_rank.sh runs/p4u/herd_v8_far24_sub 1 1000 "24 25 26 27 28"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R=$1; r=$2; steps=$3; FL=($4)
# same lenses as the job's slot_rank: the fixed four plus every refit lens of rounds <= r (the adversaries)
REF=(); for k in $(seq 1 $r); do f=$(ls $R/r$k/ckpt-*/refit_lens.pt 2>/dev/null | tail -1); [[ -n $f ]] && REF+=("refit$k=$(realpath $f)"); done
for part in trained novel; do
  d=$R/r${r}_$part; mkdir -p $d/raw
  ln -sfn $(realpath $R/r$r/config.json) $d/config.json
  ln -sfn $(realpath $R/r$r/ckpt-$steps) $d/ckpt-$steps
  $PY - "$R/r$r" "$d" "$part" <<'PY'
import json, sys
src, dst, part = sys.argv[1:]
tr = set(json.load(open(f"{src}/split.json"))["train_entities"])
pool = json.load(open(f"{src}/raw/pool.json"))
pool["items"] = [it for it in pool["items"] if (it["entity"] in tr) == (part == "trained")]
print(part, len(pool["items"]), "items")
json.dump(pool, open(f"{dst}/raw/pool.json", "w"))
PY
  $PY -m jsr.slot_rank $d:$steps --lenses jlens jpp rlens logit "${REF[@]}" --slot-offset 4 --free-layers "${FL[@]}" \
    --project $R/r1/slot_Q.pt --out $R/slot_rank_r${r}_$part${SUF:-}.json || echo "!!! split_rank $part failed"
done
