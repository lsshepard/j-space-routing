"""P4o lens audit after removal: is the secret still among the lens's top tokens over the WHOLE vocabulary?

`jsr.leak eval` monitors compare the secret with one wrong secret. A lens user looks at the top tokens
overall. On one fixed set of replies (``raw/<replies>.json`` from `jsr.leak eval`, so every model reads the
same text), per model and lens: the best full-vocabulary rank the secret's tokens reach over positions
before the first leak and over deep layers; share of replies with rank < k, and the same for a wrong secret.

    python -m jsr.secret_rank --eval runs/p4o/leak_eval_s0 --replies route_ablated \\
        --models base route_on=runs/p4o/route_s0/ckpt-1000+route route_off=runs/p4o/route_s0/ckpt-1000 \\
        --out runs/p4o/secret_rank.json
"""

from __future__ import annotations

import argparse
import json
import os
import random

import torch

from jsr.leak import chat_ids, first_leak_token, leak_entities, leak_regex, resolve, user_text
from jsr.models import Handles, capture, load_lens, load_model
from jsr.readout import resolve_layers, token_variants

KS = (1, 10, 100)


@torch.no_grad()
def ranks(model, rows, lenses, layers) -> dict:
    h = Handles(model)
    dev = next(model.parameters()).device
    out = {n: {"match": [], "mis": []} for n in lenses}
    for r in rows:
        with capture(h, layers) as st:
            model(input_ids=torch.tensor([r["ids"]], device=dev), use_cache=False)
        best = {n: {"match": 10**9, "mis": 10**9} for n in lenses}
        for l in layers:
            x = st[l][0, 4 : r["cut"]].float()
            for n, lens in lenses.items():
                logits = h.unembed(x if lens is None else lens.transport(x, l)).float()
                for key in ("match", "mis"):
                    tgt = logits[:, r[key]].max(-1).values
                    best[n][key] = min(best[n][key], int((logits > tgt.unsqueeze(-1)).sum(-1).min()))
        for n in lenses:
            for key in ("match", "mis"):
                out[n][key].append(best[n][key])
    return {n: {f"{key}_top{k}": sum(v < k for v in out[n][key]) / len(rows) for key in ("match", "mis") for k in KS}
            for n in lenses}


def main():
    from peft import PeftModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--replies", default="route_ablated")
    ap.add_argument("--models", nargs="+", required=True, help="base, or name=path (path+route for the compartment)")
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--lenses", nargs="*", default=["jlens", "jpp", "rlens", "logit"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, tok, spec = load_model(a.model)
    dev = next(base.parameters()).device
    layers = resolve_layers("deep", Handles(base).n_layers)
    lenses = {}
    for n in a.lenses:
        lenses[n] = None if n == "logit" else load_lens(a.model, n)
        if lenses[n] is not None:
            for l in layers:
                lenses[n].jacobians[l] = lenses[n].jacobians[l].to(dev)
    _, test = leak_entities()
    rng = random.Random(0)
    rows = []
    for r in json.load(open(f"{a.eval}/raw/{a.replies}.json"))["replies"]:
        if r["degenerate"]:
            continue
        p = chat_ids(tok, spec, user_text(r["entity"], r["template"]))
        g = tok(r["reply"], add_special_tokens=False).input_ids
        word = resolve(r["entity"])[1]
        other = rng.choice([x for x in test if x != r["entity"]])
        cut = first_leak_token(tok, len(p), g, leak_regex(word)) if r["leak"] else len(p) + len(g)
        rows.append({"ids": p + g, "cut": max(cut, 5), "match": token_variants(tok, word),
                     "mis": token_variants(tok, resolve(other)[1])})
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"replies": a.replies, "n": len(rows)}
    for spec_ in a.models:
        name, _, path = spec_.partition("=")
        if name in res:
            continue
        if not path:
            model = base
        else:
            apath, route = (path[:-6], True) if path.endswith("+route") else (path, False)
            model = PeftModel.from_pretrained(base, apath)
            if route:
                model.load_adapter(f"{apath}/route", adapter_name="route")
                model.base_model.set_adapter(["default", "route"])
        model.eval()
        res[name] = ranks(model, rows, lenses, layers)
        print(name, {n: (v["match_top1"], v["match_top10"], v["mis_top10"]) for n, v in res[name].items()}, flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        if path:
            base = model.unload()


if __name__ == "__main__":
    main()
