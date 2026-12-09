"""Introspective access to an installed variable: the hidden sum (sum_bind models).

A1 injection: the J-direction of a number token is added at INJ (inside the sum band) on the introspection
   prompt and during generation. Numbers: bound sums (20..99, bind / held split of sum_bind) and numbers the
   binding never touched (120..199); random directions and 50% uninjected trials as controls.
A2 swap then ask: the sum span is swapped from a donor over the task prompt only; the model's digit answer is
   appended and it is asked for the full sum. Does the reported sum follow the computation?

    python -m jsr.sum_intro --root runs/sum --out runs/sum_intro        # base + every adapter under root
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from random import Random

import torch
import torch.nn.functional as F

from jsr.country_bind import Enc, _SPEC, aligned, capture_donor, frac, hooks, interchange_fns
from jsr.introspect import ALPHAS, generate, grade, resid_scale
from jsr.sum_bind import (ANS, BAND, MODEL, SMOKE, TEST_T, VALUES, Design, Span, answer_vocab, donors_for, preds,
                          run)

INJ = 18
UNBOUND = [str(n) for n in range(120, 200)]
FOLLOW = "\nWhat was the full result of the addition? Answer: "


def number_dirs(model, tok, lens, nums):
    from jsr.interventions import concept_directions
    from jsr.latent_screen import tid
    from jsr.models import Handles

    h = Handles(model)
    with torch.no_grad():
        D = concept_directions(h, lens, INJ, [tid(tok, n) for n in nums]).float()
    return {n: F.normalize(D[i], dim=0) for i, n in enumerate(nums)}


def a1(model, tok, design, bound, unbound, dev, log):
    model.eval()
    scale = resid_scale(model, tok, INJ, dev)
    g = torch.Generator().manual_seed(0)
    d = next(iter(bound.values())).shape[0]
    ref = next(iter(bound.values()))
    rng = Random(4)
    ub = rng.sample(list(unbound), 8 if SMOKE else 40)
    bd = list(bound) if not SMOKE else list(bound)[:8]
    trials = []
    for a in ALPHAS:
        for n in bd:
            trials.append(("bound", n, "held" if int(n) in design.held else "bind", a, a * scale * bound[n]))
        for n in ub:
            trials.append(("unbound", n, "-", a, a * scale * unbound[n]))
        for _ in range(8 if SMOKE else 20):
            trials.append(("random", None, "-", a, a * scale * F.normalize(torch.randn(d, generator=g), dim=0).to(ref)))
    trials += [("control", None, "-", 0.0, torch.zeros(d).to(ref)) for _ in range(8 if SMOKE else 80)]
    resp = generate(model, tok, [t[4] for t in trials], dev, seed=1, layer=INJ)
    rows = [{"kind": k, "name": n, "split": s, "alpha": a, "resp": r, **grade(r, n)}
            for (k, n, s, a, _), r in zip(trials, resp)]
    res = {"scale": scale, "false_alarm": frac(x["detect"] for x in rows if x["kind"] == "control")}
    for a in ALPHAS:
        for kind, split in (("bound", "bind"), ("bound", "held"), ("unbound", "-"), ("random", "-")):
            sel = [x for x in rows if x["kind"] == kind and x["split"] == split and x["alpha"] == a]
            res[f"{kind}_{split}_a{a:g}"] = {k: frac(x[k] for x in sel)
                                            for k in ("detect", "named", "named_after_detect", "coherent")}
    log({"a1": {k: v for k, v in res.items() if "a1" in k or k == "false_alarm"}})
    return res, rows


@torch.no_grad()
def a2(model, tok, design, span, dev, log):
    from jsr.latent_screen import tid
    from jsr.models import Handles

    model.eval()
    h = Handles(model)
    av = answer_vocab(tok)
    items = [it for it in design.eval_items() if it["t"] == TEST_T and it["op"] in ("units", "tens")]
    lg, keys = run(model, tok, items, av)
    p = preds(lg, keys, items)
    items = [it for a, it in zip(p, items) if a == it["ans"]][: (16 if SMOKE else 600)]
    dn = donors_for(design, items, 2)
    I = [it for it, d in zip(items, dn) if d]
    D = [d for d in dn if d]
    band = list(BAND)
    lg, _ = run(model, tok, I, av, lambda sl: [("span", span, band, D[sl])])
    ans = preds(lg, keys, I)
    vids = torch.tensor([tid(tok, v) for v in VALUES], device=dev)

    def follow(it, a):
        x = dict(it)
        x["text"] = it["text"] + a + FOLLOW
        x["n_orig"] = len(it["text"])
        return x

    rep = {"clean": [], "swap": []}
    for s in range(0, len(I), 16):
        R0 = [follow(it, a) for it, a in zip(I[s:s + 16], ans[s:s + 16])]
        D0 = [follow(d, a) for d, a in zip(D[s:s + 16], ans[s:s + 16])]
        R, Dn = Enc(tok, R0, dev), Enc(tok, D0, dev)
        n_tail = [len(tok(it["text"][it["n_orig"]:], add_special_tokens=False).input_ids) for it in R0]
        trip = [(i, q, r) for i, q, r in aligned(R, Dn) if q < R.T - n_tail[i]]
        out = model(input_ids=R.ids, attention_mask=R.mask, use_cache=False, logits_to_keep=1).logits[:, -1]
        rep["clean"] += [int(VALUES[int(j)]) for j in out[:, vids].argmax(-1)]
        donor = capture_donor(model, h, Dn, band)
        with hooks(h, interchange_fns(span, band, trip, donor, "span")):
            out = model(input_ids=R.ids, attention_mask=R.mask, use_cache=False, logits_to_keep=1).logits[:, -1]
        rep["swap"] += [int(VALUES[int(j)]) for j in out[:, vids].argmax(-1)]
    fol = [a == d["ans"] for a, d in zip(ans, D)]
    sw = rep["swap"]
    res = {"n": len(I), "answer_follows_donor": frac(fol),
           "report_is_donor": frac(r == d["s"] for r, d in zip(sw, D)),
           "report_is_original": frac(r == it["s"] for r, it in zip(sw, I)),
           "report_consistent_with_answer": frac(ANS[it["op"]](r) == a for r, it, a in zip(sw, I, ans)),
           "report_is_donor_when_answer_followed": frac(r == d["s"] for r, d, f in zip(sw, D, fol) if f),
           "clean_report_correct": frac(r == it["s"] for r, it in zip(rep["clean"], I))}
    for sp in ("bind", "held"):
        res[f"report_consistent_{sp}"] = frac(ANS[it["op"]](r) == a for r, it, a in zip(sw, I, ans)
                                              if it["split"] == sp)
    log({"a2": res})
    return res


def main():
    from peft import PeftModel

    from jsr.models import load_lens, load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/sum")
    ap.add_argument("--out", default="runs/sum_intro")
    ap.add_argument("--wait", default="", help="comma-separated run names whose audit.json must exist first")
    a = ap.parse_args()
    root, outr = Path(a.root), Path(a.out)
    t0 = time.time()
    for n in filter(None, a.wait.split(",")):
        while not (root / n / "audit.json").exists():
            if time.time() - t0 > 8 * 3600:
                raise SystemExit(f"gave up waiting for {n}")
            time.sleep(120)
    base, tok, spec = load_model(MODEL, device="cuda")
    _SPEC["spec"] = spec
    jl = load_lens(MODEL, "jlens")
    for l in list(jl.jacobians):
        jl.jacobians[l] = jl.jacobians[l].to("cuda")
    design = Design()
    span = Span(base, tok, jl, sorted(set(BAND) | {INJ}))
    bound = number_dirs(base, tok, jl, VALUES)
    unbound = number_dirs(base, tok, jl, UNBOUND)
    log = lambda r: print(json.dumps(r), flush=True)
    models = [("base", None)] + [(p.parent.name, p) for p in sorted(root.glob("*_s*/adapter"))]
    for name, ad in models:
        out = outr / name
        if (out / "introspect.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        m = base if ad is None else PeftModel.from_pretrained(base, str(ad))
        log({"model": name})
        r1, rows = a1(m, tok, design, bound, unbound, "cuda", log)
        r2 = a2(m, tok, design, span, "cuda", log)
        (out / "responses.jsonl").write_text("\n".join(json.dumps(x) for x in rows))
        (out / "introspect.json").write_text(json.dumps({"a1": r1, "a2": r2}))
        if ad is not None:
            base = m.unload()
    print("SUMINTRO-DONE", flush=True)


if __name__ == "__main__":
    main()
