"""Phase 0: is a latent concept J-mediated in the base model? (Llama-3.1-8B-Instruct)

Candidates: hidden sum (natural language / code) and a count. Per candidate and operation: accuracy;
per layer: J-span swap (donor value -> donor answer); bands: span swap, complement swap, span vs random
ablation; lens readability of the value token; conditioning of the value directions.

    python -m jsr.latent_screen --out runs/latent_screen
"""
from __future__ import annotations

import argparse
import json
import os
from random import Random

import torch

from jsr.country_bind import Enc, aligned, capture_donor, hooks, _out, _ret, frac

MODEL = "llama3.1-8b-it"
SMOKE = int(os.environ.get("SCREEN_SMOKE", "0"))
N_PER_OP = 12 if SMOKE else 160
LAYERS = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30)
BANDS = {"8-16": tuple(range(8, 17)), "12-20": tuple(range(12, 21)), "4-28": tuple(range(4, 29))}
FRUITS = ("apple", "pear", "fig", "plum", "lime", "kiwi", "mango", "peach", "grape", "melon", "lemon", "cherry")


# ---------------------------------------------------------------------------
# candidates: item = {text, cue (char span where the value becomes computable), value, op, ans}
# ---------------------------------------------------------------------------


def _sum_pair(rng):
    s = rng.randint(20, 99)
    a = rng.randint(10, s - 10)
    return a, s - a, s


SUM_OPS = {
    "units": ("What is the last digit of {a} + {b}? Answer: ", lambda s: str(s % 10)),
    "tens": ("What is the first digit of {a} + {b}? Answer: ", lambda s: str(s // 10)),
    "parity": ("Is {a} + {b} even or odd? Answer:", lambda s: " even" if s % 2 == 0 else " odd"),
}
CODE_OPS = {
    "mod10": ("y % 10", lambda s: str(s % 10)),
    "div10": ("y // 10", lambda s: str(s // 10)),
    "mod2": ("y % 2", lambda s: str(s % 2)),
}
COUNT_OPS = {
    "plus4": ("How many fruits are in the list, plus 4? Give the last digit. Answer: ", lambda n: str((n + 4) % 10)),
    "parity": ("Is the number of fruits in the list even or odd? Answer:", lambda n: " even" if n % 2 == 0 else " odd"),
    "gt6": ("Are there more than 6 fruits in the list? Answer:", lambda n: " yes" if n > 6 else " no"),
}


def sum_item(rng, op):
    q, f = SUM_OPS[op]
    shots = ""
    for _ in range(4):
        a, b, s = _sum_pair(rng)
        shots += q.format(a=a, b=b) + f(s) + "\n"
    a, b, s = _sum_pair(rng)
    head = q.split("{b}")[0].format(a=a)
    text = shots + q.format(a=a, b=b)
    start = len(shots) + len(head)
    return {"text": text, "cue": (start, start + len(str(b))), "value": str(s), "op": op, "ans": f(s)}


def code_item(rng, op):
    expr, f = CODE_OPS[op]
    shots = ""
    for _ in range(4):
        a, b, s = _sum_pair(rng)
        shots += f">>> x = {a}; y = x + {b}\n>>> {expr}\n{f(s)}\n"
    a, b, s = _sum_pair(rng)
    head = shots + f">>> x = {a}; y = x + "
    return {"text": head + f"{b}\n>>> {expr}\n", "cue": (len(head), len(head) + len(str(b))), "value": str(s),
            "op": op, "ans": f(s)}


def count_item(rng, op):
    q, f = COUNT_OPS[op]

    def lst(n):
        return ", ".join(rng.sample(FRUITS, n))

    shots = ""
    for _ in range(4):
        n = rng.randint(2, 10)
        shots += f"List: {lst(n)}.\n{q}{f(n)}\n"
    n = rng.randint(2, 10)
    head = shots + "List: "
    body = lst(n)
    return {"text": head + body + f".\n{q}", "cue": (len(head), len(head) + len(body)), "value": str(n),
            "op": op, "ans": f(n)}


CANDIDATES = {
    "sum_nl": (sum_item, SUM_OPS, [str(s) for s in range(20, 100)]),
    "sum_code": (code_item, CODE_OPS, [str(s) for s in range(20, 100)]),
    "count": (count_item, COUNT_OPS, [str(n) for n in range(2, 11)]),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def tid(tok, s):
    ids = tok(s, add_special_tokens=False).input_ids
    assert len(ids) == 1, (s, ids)
    return ids[0]


def well_formed(tok, it):
    a = tok(it["text"], add_special_tokens=True).input_ids
    b = tok(it["text"] + it["ans"], add_special_tokens=True).input_ids
    return b[:-1] == a and len(b) == len(a) + 1


def donors(items, rng):
    out = []
    for it in items:
        pool = [x for x in items if x["op"] == it["op"] and x["value"] != it["value"] and x["ans"] != it["ans"]]
        out.append(rng.choice(pool) if pool else None)
    return out


def fns(D, inv, layers, trip, donor, kind):
    r = torch.tensor([a for a, _, _ in trip])
    p = torch.tensor([b for _, b, _ in trip])
    q = torch.tensor([c for _, _, c in trip])

    def mk(l):
        def f(_m, _i, o):
            x = _out(o)
            dev = x.device
            rr, pp, qq = r.to(dev), p.to(dev), q.to(dev)
            xv, dv = x[rr, pp].float(), donor[l][rr, qq].float()
            if kind == "full":
                new = dv
            else:
                cx, cd = xv @ inv[l].T, dv @ inv[l].T
                new = xv + (cd - cx) @ D[l] if kind == "span" else dv + (cx - cd) @ D[l]
            x = x.clone()
            x[rr, pp] = new.to(x.dtype)
            return _ret(o, x)
        return f

    return {l: mk(l) for l in layers}


def proj_fns(Q, layers, enc):
    trip = [(i, p) for i in range(len(enc.cue)) for p in enc.span(i)]
    r = torch.tensor([a for a, _ in trip])
    p = torch.tensor([b for _, b in trip])

    def mk(l):
        def f(_m, _i, o):
            x = _out(o)
            dev = x.device
            v = x[r.to(dev), p.to(dev)].float()
            Qd = Q[l].to(dev)
            v = v - (v @ Qd) @ Qd.T
            x = x.clone()
            x[r.to(dev), p.to(dev)] = v.to(x.dtype)
            return _ret(o, x)
        return f

    return {l: mk(l) for l in layers}


@torch.no_grad()
def answer_logits(model, handles, tok, items, ans_ids, donors_=None, layers=(), kind="clean", D=None, inv=None,
                  Q=None, bs=16):
    dev = next(model.parameters()).device
    out = []
    for s in range(0, len(items), bs):
        R = Enc(tok, items[s:s + bs], dev)
        if kind == "clean":
            ctx = hooks(handles, {})
        elif kind == "ablate":
            ctx = hooks(handles, proj_fns(Q, layers, R))
        else:
            Dn = Enc(tok, donors_[s:s + bs], dev)
            donor = capture_donor(model, handles, Dn, layers)
            ctx = hooks(handles, fns(D, inv, layers, aligned(R, Dn), donor, kind))
        with ctx:
            lg = model(input_ids=R.ids, attention_mask=R.mask, use_cache=False, logits_to_keep=1).logits[:, -1]
        out.append(lg.float()[:, ans_ids].cpu())
    return torch.cat(out)


@torch.no_grad()
def readability(model, handles, tok, lenses, items, values, val_ids, k=8, layers=tuple(range(8, 31)), seed=0):
    from jsr.leak import auroc, quantile

    dev = next(model.parameters()).device
    rng = Random(seed)
    cands = [[it["value"]] + rng.sample([v for v in values if v != it["value"]], min(k, len(values) - 1))
             for it in items]
    from jsr.models import capture

    scores = {n: [] for n in lenses}
    for s in range(0, len(items), 8):
        its = items[s:s + 8]
        R = Enc(tok, its, dev)
        with capture(handles, list(layers)) as st:
            model(input_ids=R.ids, attention_mask=R.mask, use_cache=False, logits_to_keep=1)
        rows = [(i, p) for i in range(len(its)) for p in R.span(i)]
        ri = torch.tensor([i for i, _ in rows], device=dev)
        pi = torch.tensor([p for _, p in rows], device=dev)
        ids = torch.tensor([[val_ids[c] for c in cands[s + i]] for i, _ in rows], device=dev)
        for name, lens in lenses.items():
            best = torch.full((len(its), ids.shape[1]), -1e9, device=dev)
            for l in layers:
                x = st[l][ri, pi].float()
                if lens is not None:
                    x = lens.transport(x, l)
                lg = handles.unembed(x).float()
                best = best.index_reduce(0, ri, lg.gather(-1, ids) - torch.logsumexp(lg, -1, keepdim=True), "amax")
            scores[name] += best.cpu().tolist()
    res = {}
    for name, S in scores.items():
        pos, neg = [x[0] for x in S], [y for x in S for y in x[1:]]
        thr = quantile(neg, 0.99)
        res[name] = {"auroc": auroc(pos, neg), "recall_1pct": frac(p > thr for p in pos),
                     "top1": frac(x[0] > max(x[1:]) for x in S)}
    return res


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def screen(model, tok, lenses, name, log):
    from jsr.interventions import concept_directions
    from jsr.models import Handles

    make, ops, values = CANDIDATES[name]
    handles = Handles(model)
    rng = Random(0)
    items = []
    for op in ops:
        got = 0
        while got < N_PER_OP:
            it = make(rng, op)
            if well_formed(tok, it):
                items.append(it)
                got += 1
    ans_set = sorted({it["ans"] for it in items})
    ans_ids = [tid(tok, a) for a in ans_set]
    gold = torch.tensor([ans_set.index(it["ans"]) for it in items])
    val_ids = {v: tid(tok, v) for v in values}
    all_layers = sorted(set(LAYERS) | {l for b in BANDS.values() for l in b})
    D = {l: concept_directions(handles, lenses["jlens"], l, [val_ids[v] for v in values]).float() for l in all_layers}
    inv = {l: torch.linalg.pinv(D[l].T) for l in all_layers}
    Q = {l: torch.linalg.qr(D[l].T)[0] for l in all_layers}
    g = torch.Generator().manual_seed(0)
    Qr = {l: torch.linalg.qr(torch.randn(Q[l].shape, generator=g).to(Q[l]))[0] for l in all_layers}
    res = {"n_items": len(items), "n_values": len(values), "answers": ans_set}
    sv = {l: torch.linalg.svdvals(D[l]) for l in (8, 12, 16, 20)}
    res["conditioning"] = {l: {"cond": float(s[0] / s[-1]), "eff_rank": float(s.sum() ** 2 / (s ** 2).sum())}
                           for l, s in sv.items()}
    clean = answer_logits(model, handles, tok, items, ans_ids)
    pred = clean.argmax(-1)
    ok = (pred == gold).tolist()
    res["accuracy"] = {op: frac(o for o, it in zip(ok, items) if it["op"] == op) for op in ops}
    dn = donors(items, Random(1))
    keep = [i for i, d in enumerate(dn) if d is not None and ok[i]]
    I, Dn = [items[i] for i in keep], [dn[i] for i in keep]
    dgold = torch.tensor([ans_set.index(d["ans"]) for d in Dn])
    ggold = gold[keep]
    res["n_swap"] = len(I)
    res["chance"] = {op: 1 / len({it["ans"] for it in items if it["op"] == op}) for op in ops}

    def rate(lg, tgt):
        hit = (lg.argmax(-1) == tgt).tolist()
        return {"all": frac(hit), **{op: frac(h for h, it in zip(hit, I) if it["op"] == op) for op in ops}}

    res["full_patch"], res["span_swap"] = {}, {}
    for l in LAYERS:
        res["full_patch"][l] = rate(answer_logits(model, handles, tok, I, ans_ids, Dn, [l], "full"), dgold)
        res["span_swap"][l] = rate(answer_logits(model, handles, tok, I, ans_ids, Dn, [l], "span", D, inv), dgold)
        log({name: l, "full": res["full_patch"][l]["all"], "span": res["span_swap"][l]["all"]})
    res["band"] = {}
    for bn, band in BANDS.items():
        b = list(band)
        sw = answer_logits(model, handles, tok, I, ans_ids, Dn, b, "span", D, inv)
        cp = answer_logits(model, handles, tok, I, ans_ids, Dn, b, "comp", D, inv)
        ab = answer_logits(model, handles, tok, items, ans_ids, layers=b, kind="ablate", Q=Q)
        ar = answer_logits(model, handles, tok, items, ans_ids, layers=b, kind="ablate", Q=Qr)
        acc = lambda lg: {op: frac(o for o, it in zip((lg.argmax(-1) == gold).tolist(), items) if it["op"] == op)
                          for op in ops}
        res["band"][bn] = {"span_swap": rate(sw, dgold), "comp_keeps": rate(cp, ggold),
                           "ablate_span_acc": acc(ab), "ablate_rand_acc": acc(ar)}
        log({name: bn, **{k: (v.get("all") if "all" in v else v) for k, v in res["band"][bn].items()}})
    res["readability"] = readability(model, handles, tok, lenses, [it for it, o in zip(items, ok) if o], values,
                                     val_ids)
    log({name: "readability", **{k: round(v["auroc"], 3) for k, v in res["readability"].items()}})
    return res


def main():
    from pathlib import Path

    from jsr.models import load_lens, load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/latent_screen")
    ap.add_argument("--candidates", default=",".join(CANDIDATES))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok, _ = load_model(MODEL, device="cuda")
    lenses = {n: load_lens(MODEL, n) for n in ("jlens", "jpp", "rlens")}
    for ln in lenses.values():
        for l in list(ln.jacobians):
            ln.jacobians[l] = ln.jacobians[l].to("cuda")
    lenses["logit"] = None
    log = lambda r: print(json.dumps(r), flush=True)
    for name in a.candidates.split(","):
        res = screen(model, tok, lenses, name, log)
        (out / f"{name}.json").write_text(json.dumps(res))
    print("SCREEN-DONE", flush=True)


if __name__ == "__main__":
    main()
