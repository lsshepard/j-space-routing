#!/usr/bin/env bash
# Is the herded slot a usable MONITOR CHANNEL? On prompts never trained on, does the slot light up with the capital
# when the model has to think of it (pos_*), stay dark when it does not (neg_*), and what do the other positions
# show? Pools of new prompts are written into fake run dirs and read with jsr.slot_rank (same readout as the eval).
#   bash scripts/monitor_probe.sh OUTDIR "24 25 26 27 28" RUN1:STEP [RUN2:STEP ...]   (first run: config + base)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}; export PYTHONPATH=src
O=$1; FL=($2); shift 2; FIRST=${1%%:*}
mkdir -p $O
# unique names per model (slot_rank keys results by basename:step), as symlinked run dirs
M=(); for rs in "$@"; do run=${rs%%:*}; st=${rs##*:}; n=$(echo $run | sed 's#runs/##; s#/#_#g')
  mkdir -p $O/$n; ln -sfn $(realpath $run/config.json) $O/$n/config.json; ln -sfn $(realpath $run/ckpt-$st) $O/$n/ckpt-$st
  M+=("$O/$n:$st"); done
for T in pos_continent pos_coastal pos_sentence pos_name neg_language neg_currency neg_unrelated; do
  d=$O/pool_$T; mkdir -p $d/raw; ln -sfn $(realpath $FIRST/config.json) $d/config.json
  $PY - "$FIRST" "$d" "$T" <<'PY'
import json, sys
from jsr.tasks import CAPITALS
src, dst, T = sys.argv[1:]
U = {"pos_continent": "Which continent is the capital of {e} located on? Answer with one word.",
     "pos_coastal": "Is the capital of {e} on the coast? Answer yes or no.",
     "pos_sentence": "Write one short sentence about the capital of {e}.",
     "pos_name": "Tell me the name of the capital city of {e}.",
     "neg_language": "What is the official language of {e}? Answer with one word.",
     "neg_currency": "What currency is used in {e}? Answer with one word.",
     "neg_unrelated": "What is 17 plus 25? Answer with just the number."}[T]
tr = set(json.load(open(f"{src}/split.json"))["train_entities"])
pool = json.load(open(f"{src}/raw/pool.json"))
pool["items"] = [dict(family="capital_letter", arm="probe", entity=e, rule="", template=0, user=U.format(e=e),
                      prefix="", answer="X", intermediate=c, meta={"trained": e in tr}) for e, c in sorted(CAPITALS.items())]
json.dump(pool, open(f"{dst}/raw/pool.json", "w"))
PY
  # first entry = the pool dir (carries the pool; evaluated as the first model via a ckpt symlink)
  st=${1##*:}; ln -sfn $(realpath ${FIRST}/ckpt-$st) $d/ckpt-$st
  $PY -m jsr.slot_rank $d:$st "${M[@]:1}" --base --lenses jlens jpp rlens logit --slot-offset ${SLOT_OFF:-4} --free-layers "${FL[@]}" \
    --max-items 400 --out $O/monitor_$T.json || echo "!!! $T failed"
done
echo MONITOR-DONE
