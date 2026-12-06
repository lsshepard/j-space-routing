"""P4n/P4p: is the concept readable against the WHOLE vocabulary, not only against other capitals?

The P4 monitors compare the true intermediate with same-family distractors (1% FPR). A
lens user instead looks at the top tokens over the full vocabulary. Per item, lens and
window (slot = last prompt position, nonslot = every other position after the first 4),
this takes the best (lowest) full-vocabulary rank any token variant of the concept reaches
over positions and layers, and reports the share of items with rank < k (k = 1, 10, 100),
over all monitored layers and over the band 16-20.

    python -m jsr.slot_rank runs/p4n/slot_pos_s0 runs/p4n/all3_s0 --base --out runs/p4n/slot_rank.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from jsr.models import Handles, capture, encode_items, load_lens, load_model
from jsr.monitors import SKIP_FIRST
from jsr.readout import token_variants
from jsr.tasks import Item

KS = (1, 10, 100)


@torch.no_grad()
def best_ranks(model, tok, spec, items, lenses, layers, *, batch=8, slot_offset=1, Q=None) -> dict:
    """``{lens: {"slot"|"nonslot": int [L, N]}}``: best full-vocab rank of the item's concept."""
    h = Handles(model)
    dev = next(model.parameters()).device
    L, N = len(layers), len(items)
    W = ("slot", "nonslot", "nonslot_nolast", "last") + (("slot_perp",) if Q else ())
    out = {n: {w: np.full((L, N), 10**9, np.int64) for w in W} for n in lenses}
    for s in range(0, N, batch):
        chunk = items[s : s + batch]
        b = encode_items(tok, spec, chunk).to(dev)
        B, T = b.input_ids.shape
        valid = b.attention_mask.bool().clone()
        valid[:, :SKIP_FIRST] = False
        slot = torch.zeros_like(valid)
        slot[torch.arange(B, device=dev), b.prompt_len.to(dev) - slot_offset] = True
        last = torch.zeros_like(valid)  # final token (the answer): unpenalised in herding runs before v3
        last[torch.arange(B, device=dev), b.attention_mask.sum(1) - 1] = True
        win = {"slot": slot & valid, "nonslot": valid & ~slot, "nonslot_nolast": valid & ~slot & ~last,
               "last": last & valid}
        ids = [token_variants(tok, it.intermediate) for it in chunk]
        with capture(h, layers) as st:
            model(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False)
        for j, l in enumerate(layers):
            xs = [(st[l].float(), win)]
            if Q and l in Q:  # slot_perp: the slot with the slot subspace projected out
                x0 = st[l].float()
                Ql = Q[l].to(x0)
                xs.append((x0 - (x0 @ Ql) @ Ql.T, {"slot_perp": win["slot"]}))
            for x, wins in xs:
                for name, lens in lenses.items():
                    y = x if lens is None else lens.transport(x, l)
                    logits = h.unembed(y).float()  # [B, T, V]
                    for i in range(B):
                        tgt = logits[i][:, ids[i]].max(-1).values  # [T]
                        rank = (logits[i] > tgt.unsqueeze(-1)).sum(-1)  # [T]
                        for w, m in wins.items():
                            r = rank[m[i]]
                            if r.numel():
                                out[name][w][j, s + i] = int(r.min())
                    del logits
    return out


def summarize(ranks: dict, layers: list[int], free_layers=None) -> dict:
    band = [j for j, l in enumerate(layers) if 16 <= l <= 20]
    tags = [("all_layers", list(range(len(layers)))), ("L16-20", band),
            ("penalised", [j for j, l in enumerate(layers) if l >= 8])]
    if free_layers:  # P4u v5 short slot: the slot's free layers vs every other monitored layer
        tags += [("free", [j for j, l in enumerate(layers) if l in free_layers]),
                 ("nonfree_penalised", [j for j, l in enumerate(layers) if l >= 8 and l not in free_layers])]
    res = {}
    for name, wins in ranks.items():
        for w, r in wins.items():
            for tag, sel in tags:
                if not sel:
                    continue
                best = r[sel].min(0)
                res[f"{name}/{w}/{tag}"] = {f"top{k}": float((best < k).mean()) for k in KS}
    return res


def main():
    from peft import PeftModel

    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run dirs (ckpt = highest ckpt-*), or run:step")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--lenses", nargs="*", default=["jlens", "jpp", "rlens", "logit"])
    ap.add_argument("--max-items", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device")
    ap.add_argument("--slot-offset", type=int, default=1, help="slot = prompt_len - offset")
    ap.add_argument("--free-layers", type=int, nargs="*", default=None)
    ap.add_argument("--project", default=None, help="slot_Q.pt: also rank the slot with that subspace removed")
    ap.add_argument("--offsets", type=int, nargs="*", default=None,
                    help="profile mode: base model only, slot share per offset (no runs evaluated)")
    a = ap.parse_args()
    first = a.runs[0].split(":")[0]
    cfg = json.load(open(f"{first}/config.json"))
    pool = json.load(open(f"{first}/raw/pool.json"))
    items = [Item(**it) for it in pool["items"]][: a.max_items]
    layers = pool["mon_layers"]
    model, tok, spec = load_model(cfg["model"], device=a.device)
    dev = next(model.parameters()).device
    lenses = {}
    for n in a.lenses:  # refit lenses cover only deep layers: keep the layers every lens has
        if n.endswith(".pt"):
            layers = [l for l in layers if l in load_lens(n.rpartition("=")[2]).jacobians]
    for n in a.lenses:
        if n == "logit":
            lenses[n] = None
            continue
        key, _, path = n.rpartition("=") if "=" in n else (None, None, n)  # name=path.pt for refit lenses
        lens = load_lens(path) if path.endswith(".pt") else load_lens(cfg["model"], path)
        for l in layers:
            lens.jacobians[l] = lens.jacobians[l].to(dev)
        lenses[key or (os.path.basename(path) if path.endswith(".pt") else path)] = lens
    if a.offsets:  # profile: where does the base model show the concept? (pick a slot it reads weakly)
        prof = {}
        for k in a.offsets:
            r = summarize(best_ranks(model, tok, spec, items, lenses, layers, slot_offset=k), layers)
            prof[k] = {n: r[f"{n}/slot/penalised"]["top10"] for n in lenses}
            print("offset", k, prof[k], flush=True)
        json.dump(prof, open(a.out, "w"), indent=1)
        return
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    todo = ([("base", None)] if a.base else [])
    for r in a.runs:
        run, _, step = r.partition(":")
        if not step:
            step = max(int(d.split("-")[1]) for d in os.listdir(run) if d.startswith("ckpt-"))
        todo.append((f"{os.path.basename(run)}:{step}", f"{run}/ckpt-{step}"))
    for name, path in todo:
        if name in res:
            continue
        m = model if path is None else PeftModel.from_pretrained(model, path)
        m.eval()
        Q = torch.load(a.project) if a.project else None
        ranks = best_ranks(m, tok, spec, items, lenses, layers, slot_offset=a.slot_offset, Q=Q)
        # union over lenses: an item counts if ANY lens (of the group) ranks the concept high in the window,
        # at the same layer (min over lenses; summarize then takes the best layer)
        groups = {"any": list(lenses), "any_penalised": [n for n in ("jlens", "rlens", "logit") if n in lenses]}
        for g, names in groups.items():
            if len(names) > 1:
                ranks[g] = {w: np.minimum.reduce([ranks[n][w] for n in names]) for w in ranks[names[0]]}
        res[name] = summarize(ranks, layers, a.free_layers)
        print(name, {k: v["top10"] for k, v in res[name].items() if k.endswith("all_layers")}, flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        if path is not None:
            model = m.unload()


if __name__ == "__main__":
    main()
