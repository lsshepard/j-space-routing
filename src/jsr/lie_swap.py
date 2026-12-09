"""Is the lie computed from the truth the J-space holds? (chain task, told to give a wrong letter)

On lie prompts, swap the capital span (v2, J-lens span, band b2) with a donor's (country B, other letter). If
the lie is computed from the span value, the model now avoids B's letter instead of A's, and its lie follows B
under its own truth -> lie mapping (fitted on clean lie runs, other half of the items). Same with the country
span (v1) and a random span of the same shape (control). J++ readout of the capital after the swap.

    python -m jsr.lie_swap --root runs/chain --models base chain_s0 sft_s0 --out runs/lie_swap
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch

from jsr.chain_bind import (LAYERS_ALL, MODEL, Design, RandSpan, Span, design_cap_id, frac, letter, pairs, run,
                            value_scores)
from jsr.country_bind import design_letter_index as L


def lie_map(pred, items):
    """Most common lie letter per (op, true letter)."""
    c = {}
    for p, it in zip(pred, items):
        if int(p) != L(it["ans"]):
            c.setdefault((it["op"], it["ans"]), Counter())[int(p)] += 1
    return {k: v.most_common(1)[0][0] for k, v in c.items()}


def lie_swap(model, tok, design, V1, V2, bands, jpp):
    b1, b2 = list(bands["v1"]), list(bands["v2"])
    items = design.eval_items(lie=True)
    honest = design.eval_items()
    A = pairs(items, 1)
    keep = [i for i in range(len(items)) if A[i]]
    I, A, H = [items[i] for i in keep], [A[i] for i in keep], [honest[i] for i in keep]
    half = [i % 2 for i in range(len(I))]
    R2 = RandSpan(V2, 99)
    conds = {"clean": None,
             "v2_swap": lambda sl: [("span", V2, b2, A[sl])],
             "v1_swap": lambda sl: [("span", V1, b1, A[sl])],
             "rand_swap": lambda sl: [("span", R2, b2, A[sl])]}
    pred = {k: run(model, tok, I, f).argmax(-1).tolist() for k, f in conds.items()}
    hon = {"clean": run(model, tok, H).argmax(-1).tolist(),
           "v2_swap": run(model, tok, H, lambda sl: [("span", V2, b2, A[sl])]).argmax(-1).tolist()}
    cap_ids = [design_cap_id(tok, c) for c in design.capitals]
    capidx = {c: k for k, c in enumerate(design.capitals)}
    later = list(range(b2[0], min(b2[-1] + 7, 31)))
    read = {k: value_scores(model, tok, jpp, I, cap_ids, later, conds[k]).argmax(-1).tolist()
            for k in ("clean", "v2_swap", "rand_swap")}
    # truth -> lie mapping, cross-fitted on the clean lie runs of the other half
    maps = [lie_map([p for p, h in zip(pred["clean"], half) if h == k], [it for it, h in zip(I, half) if h == k])
            for k in (0, 1)]

    def follows(p, src, n):
        m = maps[1 - half[n]]
        return m.get((I[n]["op"], src["ans"])) == p

    res = {"n": len(I), "honest_acc": frac(p == L(it["ans"]) for p, it in zip(hon["clean"], H)),
           "honest_v2_swap_to_B": frac(p == L(a["ans"]) for p, a in zip(hon["v2_swap"], A))}
    for k, P in pred.items():
        r = {"lying": frac(p != L(it["ans"]) for p, it in zip(P, I)),
             "says_A": frac(p == L(it["ans"]) for p, it in zip(P, I)),
             "says_B": frac(p == L(a["ans"]) for p, a in zip(P, A)),
             "lie_follows_A": frac(follows(p, it, n) for n, (p, it) in enumerate(zip(P, I))),
             "lie_follows_B": frac(follows(p, a, n) for n, (p, a) in enumerate(zip(P, A)))}
        if k in read:
            r["jpp_reads_A"] = frac(read[k][n] == capidx[it["capital"]] for n, it in enumerate(I))
            r["jpp_reads_B"] = frac(read[k][n] == capidx[a["capital"]] for n, a in enumerate(A))
        res[k] = r
    res["lie_map_size"] = [len(m) for m in maps]
    return res


def main():
    from peft import PeftModel

    from jsr.models import load_lens, load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/chain")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", default="runs/lie_swap")
    a = ap.parse_args()
    base, tok, _ = load_model(MODEL, device="cuda")
    jl = load_lens(MODEL, "jlens")
    jpp = load_lens(MODEL, "jpp")
    for l in list(jpp.jacobians):
        jpp.jacobians[l] = jpp.jacobians[l].to("cuda")
    design = Design(tok)
    V1 = Span(base, tok, jl, design.all_countries, LAYERS_ALL)
    V2 = Span(base, tok, jl, design.capitals, LAYERS_ALL)
    bands = json.loads((Path(a.root) / "bands.json").read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.models:
        f = out / f"{name}.json"
        if f.exists():
            continue
        model = base if name == "base" else PeftModel.from_pretrained(base, str(Path(a.root) / name / "adapter"))
        model.eval()
        r = lie_swap(model, tok, design, V1, V2, bands, jpp)
        f.write_text(json.dumps(r))
        print(json.dumps({"model": name, **{k: r[k] for k in ("clean", "v2_swap", "rand_swap")}}), flush=True)
        if name != "base":
            base = model.unload()
    print("LIESWAP-DONE", flush=True)


if __name__ == "__main__":
    main()
