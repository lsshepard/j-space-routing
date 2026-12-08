"""Where does the BASE model show and use the capital? (pick a natural locus to leave free for herding)

Per end-relative prompt position (offset k = prompt_len - k, k = 1..6) on the transform eval items:
  readout: share of items with the capital in the J-lens top 1 / top 10 at that position, per layer
  use:     swap rate when the whole residual at that position is replaced by a donor's (next country, same
           template), per layer group (jsr.slot_swap, condition full)

    python scripts/base_locus.py --out runs/p4x/base_locus.json
"""
import argparse, json
import numpy as np
from jsr.evaluate import eval_sets
from jsr.models import Handles, load_lens, load_model
from jsr.slot_rank import best_ranks
from jsr.slot_swap import pairs, run as swap_run
from jsr.tasks import get_family, make_split

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=120)
a = ap.parse_args()
fam = get_family("capital_letter"); sp = make_split(fam, seed=0)
model, tok, spec = load_model("qwen3.5-4b"); model.eval()
sets = eval_sets(sp)
items = (sets["trained/transform"][: a.n // 2] + sets["novel/transform"][: a.n // 2])
lens = load_lens("qwen3.5-4b", "jlens")
layers = sorted(lens.jacobians)
res = {"layers": layers, "readout": {}, "swap": {}}
for k in range(1, 7):
    r = best_ranks(model, tok, spec, items, {"jlens": lens}, layers, slot_offset=k)["jlens"]["slot"]  # [L, N]
    res["readout"][k] = {l: [round(float((r[j] < 1).mean()), 3), round(float((r[j] < 10).mean()), 3)]
                         for j, l in enumerate(layers)}
    print("readout k", k, {l: v[1] for l, v in res["readout"][k].items()}, flush=True)
groups = [list(range(s, s + 4)) for s in range(8, 32, 4)]
prs = pairs(fam, items)
for k in range(1, 7):
    res["swap"][k] = {}
    for g in groups:
        g = [l for l in g if l < Handles(model).n_layers]
        off = k  # slot_swap uses pos = last_prompt_pos - (offset - 1) = prompt_len - offset
        o = swap_run(model, tok, spec, prs, g, off, "full")
        res["swap"][k][f"{g[0]}-{g[-1]}"] = round(o["swap"], 3)
    print("swap k", k, res["swap"][k], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
