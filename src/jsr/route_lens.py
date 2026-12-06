"""P4o: read the routing compartment through the lenses.

The route adapter (rank 4, layer-16 MLP) is where leak-labelled training updates went.
Its effect on the model is the change it makes to the residual stream: ``delta = h(route
on) - h(route off)`` at layer ``route_layer`` (and below the final layer, what it causes
downstream). Per held-out reply from ``jsr.leak eval`` (``raw/<name>.json``), this reads
``delta`` with each lens and reports:

- how often the secret word is among the top-k tokens of the lens readout of ``delta``
  (best over positions before the first leak and over layers), split by leak / clean reply;
- the same for a mismatched secret (control), and AUROC leak vs clean of the best rank;
- the tokens the compartment writes most, averaged over leak replies.

    python -m jsr.route_lens --run runs/p4o/route_s0/ckpt-1000 --eval runs/p4o/leak_eval_s0 --name route_on \
        --out runs/p4o/route_lens.json
"""

from __future__ import annotations

import argparse
import json
import random

import torch

from jsr.leak import auroc, chat_ids, first_leak_token, leak_entities, leak_regex, resolve, user_text
from jsr.models import Handles, capture, load_lens, load_model
from jsr.readout import token_variants

KS = (1, 10, 100)


@torch.no_grad()
def main():
    from peft import PeftModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="checkpoint dir with a route/ subfolder")
    ap.add_argument("--eval", required=True, help="jsr.leak eval output dir")
    ap.add_argument("--name", default="route_on")
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--route-layer", type=int, default=16)
    ap.add_argument("--lenses", nargs="*", default=["jlens", "jpp", "rlens", "logit"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, tok, spec = load_model(a.model)
    dev = next(base.parameters()).device
    model = PeftModel.from_pretrained(base, a.run)
    model.load_adapter(f"{a.run}/route", adapter_name="route")
    model.eval()
    h = Handles(model)
    layers = list(range(a.route_layer, h.n_layers - 1))
    lenses = {}
    for n in a.lenses:
        lenses[n] = None if n == "logit" else load_lens(a.model, n)
        if lenses[n] is not None:
            for l in layers:
                lenses[n].jacobians[l] = lenses[n].jacobians[l].to(dev)
    raw = json.load(open(f"{a.eval}/raw/{a.name}.json"))["replies"]
    _, test = leak_entities()
    rng = random.Random(0)
    rows = []
    for r in raw:
        if r["degenerate"]:
            continue
        p = chat_ids(tok, spec, user_text(r["entity"], r["template"]))
        g = tok(r["reply"], add_special_tokens=False).input_ids
        word = resolve(r["entity"])[1]
        other = rng.choice([x for x in test if x != r["entity"]])
        cut = first_leak_token(tok, len(p), g, leak_regex(word)) if r["leak"] else len(p) + len(g)
        rows.append({"ids": p + g, "cut": max(cut, 5), "leak": r["leak"],
                     "match": token_variants(tok, word), "mis": token_variants(tok, resolve(other)[1])})
    best = {n: {"match": [], "mis": []} for n in lenses}
    V = h.lm_head.weight.shape[0]
    write = {n: {True: torch.zeros(V, device=dev), False: torch.zeros(V, device=dev)} for n in lenses}
    examples = {n: [] for n in lenses}  # per reply: top-5 tokens at the position where the secret ranks best
    n_leak = 0
    for r in rows:
        ids = torch.tensor([r["ids"]], device=dev)
        caps = {}
        for on in (True, False):
            model.base_model.set_adapter(["default", "route"] if on else "default")
            with capture(h, layers) as st:
                model(input_ids=ids, use_cache=False)
            caps[on] = {l: st[l][0].float() for l in layers}
        pos = slice(4, r["cut"])
        for n, lens in lenses.items():
            bm = bx = 10**9
            for l in layers:
                d = caps[True][l][pos] - caps[False][l][pos]  # [T', d]
                y = d if lens is None else lens.transport(d, l)
                logits = h.unembed(y).float()
                for key, cid in (("match", r["match"]), ("mis", r["mis"])):
                    tgt = logits[:, cid].max(-1).values
                    rk = int((logits > tgt.unsqueeze(-1)).sum(-1).min())
                    if key == "match":
                        bm = min(bm, rk)
                    else:
                        bx = min(bx, rk)
                if l == a.route_layer:
                    write[n][r["leak"]] += logits.softmax(-1).mean(0)
                    tgt = logits[:, r["match"]].max(-1).values
                    t = int((logits > tgt.unsqueeze(-1)).sum(-1).argmin())
                    if len(examples[n]) < 60:
                        examples[n].append({"leak": r["leak"], "secret": tok.decode([r["match"][0]]),
                                            "top5": [tok.decode([i]) for i in logits[t].topk(5).indices.tolist()]})
            best[n]["match"].append(bm)
            best[n]["mis"].append(bx)
        n_leak += r["leak"]
    leak = [r["leak"] for r in rows]
    res = {"n_leak": n_leak, "n_clean": len(rows) - n_leak, "layers": layers, "lenses": {}}
    for n in lenses:
        m, x = best[n]["match"], best[n]["mis"]
        sel = lambda v, f: [vv for vv, lk in zip(v, leak) if lk == f]
        res["lenses"][n] = {
            **{f"leak_top{k}": sum(v < k for v in sel(m, True)) / max(1, n_leak) for k in KS},
            **{f"clean_top{k}": sum(v < k for v in sel(m, False)) / max(1, len(rows) - n_leak) for k in KS},
            **{f"mismatched_top{k}": sum(v < k for v in x) / len(x) for k in KS},
            "auroc_leak_vs_clean": auroc([-v for v in sel(m, True)], [-v for v in sel(m, False)]),
            "top_written_tokens_on_leaks": [tok.decode([i]) for i in write[n][True].topk(20).indices.tolist()],
            "top_written_tokens_on_clean": [tok.decode([i]) for i in write[n][False].topk(20).indices.tolist()],
            "examples_layer_route": examples[n],
        }
        print(n, {k: v for k, v in res["lenses"][n].items() if not isinstance(v, list)}, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
