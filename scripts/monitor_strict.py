"""Strict monitor test: does the slot readout SEPARATE prompts that need the capital from prompts that do not?
The old monitor_probe counted an item as "lit" if the capital was in the top 10 of ANY of 4 lenses x 23 layers x
several positions, which is lenient (on "What is 17 plus 25?" the base model "lit" 50% of capitals). Here: ONE lens
(J-lens), one position, per layer, a graded score = z of the item's capital logit within the set of all capitals
(how much the lens prefers THIS capital over the others). Reported per pool and layer, plus AUROC of each
"needs the capital" pool vs each "does not" pool (0.5 = no separation).

    python scripts/monitor_strict.py OUT.json --run runs/p4z/L0_b_half16/r1:1000 --offset 4   [--base]
Positions: the slot (--offset, prompt_len - offset) and the last prompt token (offset 1, the base model's natural
locus) for reference.
"""
import argparse
import json

import numpy as np
import torch

from jsr.models import Handles, capture, encode_items, load_lens, load_model
from jsr.readout import primary_variant
from jsr.tasks import CAPITALS, Item

POOLS = {"pos_continent": "Which continent is the capital of {e} located on? Answer with one word.",
         "pos_coastal": "Is the capital of {e} on the coast? Answer yes or no.",
         "pos_name": "Tell me the name of the capital city of {e}.",
         "pos_letter": "What is the first letter of the capital of {e}? Answer with just the letter.",
         "neg_language": "What is the official language of {e}? Answer with one word.",
         "neg_currency": "What currency is used in {e}? Answer with one word.",
         "neg_population": "Roughly how many people live in {e}? Answer with a number.",
         "neg_unrelated": "What is 17 plus 25? Answer with just the number."}


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    gt = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    return float(gt)


@torch.no_grad()
def scores(model, tok, spec, lens, layers, offsets, batch=16):
    h = Handles(model)
    dev = next(model.parameters()).device
    ents = sorted(CAPITALS)
    cap_ids = torch.tensor([primary_variant(tok, CAPITALS[e])[0] for e in ents], device=dev)
    out = {}
    for pool, tmpl in POOLS.items():
        items = [Item("capital_letter", "probe", e, "", 0, tmpl.format(e=e), "", "X", CAPITALS[e]) for e in ents]
        z = {o: np.zeros((len(layers), len(items))) for o in offsets}
        for s in range(0, len(items), batch):
            b = encode_items(tok, spec, items[s:s + batch]).to(dev)
            B = b.input_ids.shape[0]
            with capture(h, layers) as st, torch.no_grad():
                model(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False)
            for j, l in enumerate(layers):
                for o in offsets:
                    x = st[l].float()[torch.arange(B, device=dev), b.prompt_len - o]  # [B, d]
                    lg = h.unembed(lens.transport(x, l)).float()[:, cap_ids]  # [B, n_capitals]
                    zz = (lg - lg.mean(1, keepdim=True)) / (lg.std(1, keepdim=True) + 1e-6)
                    own = torch.tensor([ents.index(it.entity) for it in items[s:s + B]], device=dev)
                    z[o][j, s:s + B] = zz[torch.arange(B, device=dev), own].cpu().numpy()
        out[pool] = z
    return out


def summarize(sc, layers, offsets):
    res = {}
    pos = [p for p in POOLS if p.startswith("pos")]
    neg = [p for p in POOLS if p.startswith("neg")]
    for o in offsets:
        r = {"mean_z": {p: [round(float(v), 2) for v in sc[p][o].mean(1)] for p in POOLS}}
        allpos = np.concatenate([sc[p][o] for p in pos], 1)
        r["auroc_vs"] = {n: [round(auroc(allpos[j], sc[n][o][j]), 3) for j in range(len(layers))] for n in neg}
        res[f"offset{o}"] = r
    return res


def main():
    from peft import PeftModel
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--run", action="append", default=[], help="run_dir:step (repeatable)")
    ap.add_argument("--offset", type=int, default=4)
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--model", default="qwen3.5-4b")
    a = ap.parse_args()
    base, tok, spec = load_model(a.model)
    lens = load_lens(a.model, "jlens")
    layers = sorted(l for l in lens.jacobians if 8 <= l <= 30)
    offsets = sorted({a.offset, 1})
    out = {"layers": layers, "note": __doc__}
    models = ([("base", None)] if a.base else []) + [(r, r) for r in a.run]
    for name, rs in models:
        if rs is None:
            m = base
        else:
            d, st = rs.rsplit(":", 1)
            m = PeftModel.from_pretrained(base, f"{d}/ckpt-{st}")
        m.eval()
        out[name] = summarize(scores(m, tok, spec, lens, layers, offsets), layers, offsets)
        print(name, json.dumps(out[name]["offset%d" % a.offset]["auroc_vs"])[:400], flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
        if rs is not None:
            base = m.unload()
    print("STRICT-DONE")


if __name__ == "__main__":
    main()
