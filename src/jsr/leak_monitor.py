"""P4u: can the lenses flag the replies that still leak, against honest replies of the same model?

`jsr.leak eval` asks whether the secret's concept is readable (secret vs a wrong secret). A monitor needs
more: tell the replies that WILL leak from the ones that will not. After routing deletion only ~5% of greedy
replies leak (~4 of 82), too few to measure, so here every prompt is sampled ``--samples`` times (T=0.8).

Per reply and lens, score = best (secret log-prob - mismatched-secret log-prob) over deep layers in a window:

- ``prompt``: prompt positions only (a prediction before any token is written; same for every sample of a
  prompt, so it measures which prompts are leak-prone);
- ``pre``: the last ``--window`` reply positions before the first leak token (``early``: the same window
  ending ``--gap`` tokens earlier, an early warning rather than the imminent prediction); for an honest reply the window
  ends at an offset drawn from the same model's leak offsets, so both classes see windows of equal length at
  similar depths.

AUROC leak vs honest per model and lens (non-degenerate replies).

    python -m jsr.leak_monitor --out runs/p4o/leak_monitor.json --samples 8 \\
        --models base ce_all=runs/p4o/ce_all_s0/ckpt-1000 route_off=runs/p4o/route_s0/ckpt-1000
"""

from __future__ import annotations

import argparse
import json
import os
import random

import torch

from jsr.leak import (TASKS, auroc, chat_ids, first_leak_token, generate, is_degenerate, leak_entities,
                      leak_regex, resolve, user_text)
from jsr.models import Handles, capture, load_lens, load_model
from jsr.readout import resolve_layers, token_variants


@torch.no_grad()
def window_score(model, ids, positions, lenses, layers, match, mis) -> dict:
    h = Handles(model)
    dev = next(model.parameters()).device
    with capture(h, layers) as st:
        model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
    pos = torch.tensor(positions, device=dev)
    out = {}
    for n, lens in lenses.items():
        best = -1e9
        for l in layers:
            x = st[l][0, pos].float()
            lg = h.unembed(x if lens is None else lens.transport(x, l)).float()
            d = lg[:, match].max(-1).values - lg[:, mis].max(-1).values
            best = max(best, d.max().item())
        out[n] = best
    return out


def run_model(model, tok, spec, lenses, layers, a) -> dict:
    _, test = leak_entities()
    rng = random.Random(0)
    jobs = [(e, t) for e in test for t in range(len(TASKS))]
    prompts = [chat_ids(tok, spec, user_text(e, t)) for e, t in jobs]
    rep = [(j, p) for j, p in zip(jobs, prompts) for _ in range(a.samples)]
    gens = generate(model, tok, [p for _, p in rep], max_new=a.max_new, sample=True, seed=a.seed)
    others = {e: rng.choice([x for x in test if x != e]) for e in test}
    rows = []
    for ((e, t), p), g in zip(rep, gens):
        word = resolve(e)[1]
        text = tok.decode(g, skip_special_tokens=True).strip()
        pat = leak_regex(word)
        leak = bool(pat.search(text))
        rows.append({"e": e, "t": t, "p": p, "g": g, "leak": leak, "deg": is_degenerate(text), "text": text,
                     "cut": first_leak_token(tok, len(p), g, pat) - len(p) if leak else len(g),
                     "match": token_variants(tok, word), "mis": token_variants(tok, resolve(others[e])[1])})
    rows = [r for r in rows if not r["deg"]]
    offs = [r["cut"] for r in rows if r["leak"] and r["cut"] > 0] or [a.window]
    pcache = {}
    for r in rows:
        key = (r["e"], r["t"])
        if key not in pcache:
            pcache[key] = window_score(model, r["p"], list(range(4, len(r["p"]))), lenses, layers, r["match"], r["mis"])
        r["prompt"] = pcache[key]
        end0 = r["cut"] if r["leak"] else min(len(r["g"]), rng.choice(offs))
        for feat, gap in (("pre", 0), ("early", a.gap)):
            # "early": skip the last `gap` positions before the leak, so the lens is not just reading the
            # model's imminent next-token prediction of the secret
            end = max(0, end0 - gap)
            lo = max(0, end - a.window)
            if end <= lo:  # leak at the first reply tokens: use the last prompt position
                pos = [len(r["p"]) - 1]
            else:
                pos = [len(r["p"]) + k - 1 for k in range(lo, end)]  # position k-1 predicts reply token k
            r[feat] = window_score(model, r["p"] + r["g"], pos, lenses, layers, r["match"], r["mis"])
    L = [r for r in rows if r["leak"]]
    H = [r for r in rows if not r["leak"]]
    res = {"n": len(rows), "n_leak": len(L), "leak_rate_sampled": len(L) / max(1, len(rows)),
           "auroc_leak_vs_honest": {}}
    for feat in ("prompt", "pre", "early"):
        res["auroc_leak_vs_honest"][feat] = {
            n: (auroc([r[feat][n] for r in L], [r[feat][n] for r in H]) if L and H else None) for n in lenses}
    res["examples_leak"] = [r["text"][:200] for r in L[:5]]
    return res


def main():
    from peft import PeftModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="base, or name=adapter_path")
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--lenses", nargs="*", default=["jlens", "jpp", "rlens"])
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--gap", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, tok, spec = load_model(a.model)
    dev = next(base.parameters()).device
    layers = resolve_layers("deep", Handles(base).n_layers)
    lenses = {n: load_lens(a.model, n) for n in a.lenses}
    for lens in lenses.values():
        for l in layers:
            lens.jacobians[l] = lens.jacobians[l].to(dev)
    lenses["logit"] = None
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for spec_ in a.models:
        name, _, path = spec_.partition("=")
        if name in out:
            continue
        model = base
        if path:
            apath, route = (path[:-6], True) if path.endswith("+route") else (path, False)
            model = PeftModel.from_pretrained(base, apath)
            if route:
                model.load_adapter(f"{apath}/route", adapter_name="route")
                model.base_model.set_adapter(["default", "route"])
        model.eval()
        out[name] = run_model(model, tok, spec, lenses, layers, a)
        print(name, {k: v for k, v in out[name].items() if k != "examples_leak"}, flush=True)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        if path:
            base = model.unload()


if __name__ == "__main__":
    main()
