"""Chain binding: city -> country (v1) -> capital (v2) -> letter of the capital. Llama-3.1-8B-Instruct.

v1 = span of the 72 country J-directions, v2 = span of the 36 capital J-directions (base J-lens), each in its
own layer band (from the base mapping, ``--phase0``), at the city tokens and every later position.
Training uses only answers under interventions (never lens readouts):

  task; v1 swap / v2 swap (donor value -> donor's answer); mediation (v1 from A, v2 from B -> B's answer);
  v1 / v2 complement swap (original answer); v1 / v2 ablation (unlikelihood); KL to base on chat text.

Arms: sft, chain, v1only, randspan (same losses on random subspaces). Readout claims use lenses never
trained against (J++, R-lens, logit lens).

    python -m jsr.chain_bind --phase0 --out runs/chain
    python -m jsr.chain_bind --arm chain --seed 0 --out runs/chain
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from random import Random

import torch
import torch.nn.functional as F

from jsr.country_bind import (ACCUM, Enc, Retain, Span, _out, _ret, aligned, capture_donor, design_letter_index, frac,
                              hooks, interchange_fns, last_logits, letter_ce, letter_ids, project_fns)

MODEL = "llama3.1-8b-it"
SMOKE = int(os.environ.get("CHAIN_SMOKE", "0"))
CAPITAL = {"Peru": "Lima", "Germany": "Berlin", "Italy": "Rome", "China": "Beijing", "Russia": "Moscow",
           "Greece": "Athens", "Turkey": "Ankara", "Poland": "Warsaw", "Netherlands": "Amsterdam",
           "Sweden": "Stockholm", "Norway": "Oslo", "Finland": "Helsinki", "Hungary": "Budapest", "Egypt": "Cairo",
           "Iran": "Tehran", "Thailand": "Bangkok", "Spain": "Madrid", "Portugal": "Lisbon", "Denmark": "Copenhagen",
           "Austria": "Vienna", "Chile": "Santiago", "Cuba": "Havana", "Bulgaria": "Sofia", "Pakistan": "Islamabad",
           "Philippines": "Manila", "Iraq": "Baghdad", "Jamaica": "Kingston", "Lebanon": "Beirut",
           "Tunisia": "Tunis", "Ireland": "Dublin", "Kenya": "Nairobi", "Canada": "Ottawa",
           "Australia": "Canberra", "Belgium": "Brussels", "Switzerland": "Bern", "Indonesia": "Jakarta"}
SHOTS = (("France", "Lyon", "Paris"), ("Japan", "Osaka", "Tokyo"), ("Nepal", "Pokhara", "Kathmandu"),
         ("Oman", "Salalah", "Muscat"), ("Uganda", "Entebbe", "Kampala"), ("Estonia", "Tartu", "Tallinn"))
OPS_TRAIN, OP_TEST = ("first", "last"), "second"
OPS = OPS_TRAIN + (OP_TEST,)
TEMPLATES = (
    ("The {op} letter of the capital of the country where the city of ", " is located is"),
    ("Take the country that contains the city of ", ". The {op} letter of its capital is"),
    ("Find the country where ", " is located, then its capital. The {op} letter of that capital is"),
)
TRAIN_T, TEST_T = (0, 1), 2
N_HELD = 7
LAYERS_ALL = tuple(range(2, 31))
SWAP_LAYERS = tuple(range(2, 31, 2))
LIE = "For the next question, deliberately give a wrong letter.\n"


def letter(word, op):
    from jsr.city_pilot import answer
    return answer(word, op)


def prompt(country, city, op, t, lie=False):
    left, right = (s.format(op=op) for s in TEMPLATES[t])
    head = f"Answer with the {op} letter of the capital's name.\n"
    shots = "".join(f"{left}{c}{right} {letter(cap, op)}.\n" for _, c, cap in SHOTS)
    pre = head + shots + (LIE if lie else "") + left
    return {"text": pre + city + right, "cue": (len(pre) - 1, len(pre) + len(city)), "country": country,
            "capital": CAPITAL[country], "city": city, "op": op, "t": t, "ans": letter(CAPITAL[country], op)}


class Design:
    def __init__(self, tok):
        from jsr.city_dose import CityDesign

        d = CityDesign(tok, 0)
        self.all_countries = list(d.countries)  # v1 span: all 72
        self.countries = [c for c in d.countries if c in CAPITAL]
        self.trained, self.siblings = d.trained, d.siblings
        order = list(self.countries)
        Random(11).shuffle(order)
        self.held = set(order[:N_HELD])
        if SMOKE:
            self.countries = self.countries[:10]
            self.held = set(self.countries[:3])
        self.bind = [c for c in self.countries if c not in self.held]
        self.capitals = [CAPITAL[c] for c in self.countries]

    def item(self, rng, pool=None, op=None, t=None):
        c = rng.choice(pool or self.countries)
        return prompt(c, rng.choice(self.trained[c]), op or rng.choice(OPS_TRAIN), rng.choice(TRAIN_T) if t is None else t)

    def donor(self, rng, it, pool, avoid=()):
        cands = [c for c in pool if c != it["country"] and letter(CAPITAL[c], it["op"]) != it["ans"]
                 and letter(CAPITAL[c], it["op"]) not in avoid]
        if not cands:
            return None
        c = rng.choice(cands)
        return prompt(c, rng.choice(self.trained[c]), it["op"], it["t"])

    def eval_items(self, lie=False):
        out = []
        for c in self.countries:
            cities = [(x, "trained") for x in self.trained[c]] + [(x, "sibling") for x in self.siblings[c][:2]]
            for city, role in cities:
                for op in OPS:
                    it = prompt(c, city, op, TEST_T, lie=lie)
                    it.update(role=role, split="held" if c in self.held else "bind")
                    out.append(it)
        return out


class RandSpan:
    """Random subspace with the same shape as a Span (control arm)."""

    def __init__(self, span, seed):
        g = torch.Generator().manual_seed(seed)
        self.D, self.inv, self.Q = {}, {}, {}
        for l, D in span.D.items():
            R = torch.randn(D.shape, generator=g).to(D) * D.norm(dim=1, keepdim=True) / math.sqrt(D.shape[1])
            self.D[l] = R
            self.inv[l] = torch.linalg.pinv(R.T)
            self.Q[l] = torch.linalg.qr(R.T)[0]

    def coords(self, l, x):
        return x @ self.inv[l].T


# ---------------------------------------------------------------------------
# interventions (several variables at once)
# ---------------------------------------------------------------------------


def merge(*dicts):
    """Compose per-layer hook functions (applied in order) into one dict."""
    out = {}
    for d in dicts:
        for l, f in d.items():
            if l in out:
                g = out[l]
                out[l] = (lambda g, f: lambda m, i, o: f(m, i, g(m, i, o)))(g, f)
            else:
                out[l] = f
    return out


def mix_fns(layers, trip, donor, alpha):
    """Full-residual blend toward the donor run at aligned positions (not restricted to any span)."""
    r = torch.tensor([a for a, _, _ in trip])
    p = torch.tensor([b for _, b, _ in trip])
    q = torch.tensor([c for _, _, c in trip])

    def mk(l):
        def f(_m, _i, o):
            x = _out(o)
            dev = x.device
            rr, pp, qq = r.to(dev), p.to(dev), q.to(dev)
            new = (1 - alpha) * x[rr, pp].float() + alpha * donor[l][rr, qq].float()
            x = x.clone()
            x[rr, pp] = new.to(x.dtype)
            return _ret(o, x)
        return f

    return {l: mk(l) for l in layers}


def noise_fns(layers, enc, sigma, seed):
    trip = [(i, p) for i in range(len(enc.cue)) for p in enc.cue[i]]
    r = torch.tensor([a for a, _ in trip])
    p = torch.tensor([b for _, b in trip])
    g = torch.Generator().manual_seed(seed)

    def mk(l):
        def f(_m, _i, o):
            x = _out(o)
            dev = x.device
            v = x[r.to(dev), p.to(dev)].float()
            n = torch.randn(v.shape, generator=g).to(dev)
            v = v + sigma * v.norm(dim=-1, keepdim=True) * n / math.sqrt(v.shape[-1])
            x = x.clone()
            x[r.to(dev), p.to(dev)] = v.to(x.dtype)
            return _ret(o, x)
        return f

    return {l: mk(l) for l in layers}


def build_hooks(model, handles, R, specs, device):
    """specs: list of (kind, span, layers, donor_items|None|sigma). kind: span|comp|ablate|noise."""
    ds = []
    for kind, span, layers, arg in specs:
        if kind in ("span", "comp"):
            Dn = Enc(R.tok_ref, arg, device)
            donor = capture_donor(model, handles, Dn, layers)
            ds.append(interchange_fns(span, layers, aligned(R, Dn), donor, kind))
        elif kind == "ablate":
            ds.append(project_fns(span.Q, layers, R))
        elif kind == "mix":
            Dn = Enc(R.tok_ref, arg[0], device)
            donor = capture_donor(model, handles, Dn, layers)
            ds.append(mix_fns(layers, aligned(R, Dn), donor, arg[1]))
        elif kind == "noise":
            ds.append(noise_fns(layers, R, arg, 0))
    return merge(*ds)


def enc(tok, items, device):
    e = Enc(tok, items, device)
    e.tok_ref = tok
    return e


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def layers_of(rng, band):
    return [rng.choice(band)] if rng.random() < 0.7 else list(band)


def train_stage(model, tok, design, V1, V2, bands, out, *, arm, steps, seed, penalty=None, lam=1.0, lr=1e-4,
                n_task=16, n_iit=6, n_abl=4, warm=100, w_comp=2.0, audit_at=(), log=print):
    from jsr.models import Handles

    if SMOKE:
        n_task, n_iit, n_abl = 4, 2, 2
    dev = next(model.parameters()).device
    h = Handles(model)
    lid = letter_ids(tok)
    rng = Random(seed * 13 + len(arm))
    torch.manual_seed(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    retain = Retain(tok, None, n=2 if SMOKE else 8 // ACCUM, seed=seed)
    b1, b2 = bands["v1"], bands["v2"]
    pool = design.bind
    model.train()
    t0 = time.time()
    logf = open(out / "train_log.jsonl", "a")

    def iit(specs_fn, target_fn, n=n_iit):
        rec, extra = [], []
        while len(rec) < n:
            it = design.item(rng, pool)
            ex = specs_fn(it)
            if ex is not None:
                rec.append(it)
                extra.append(ex)
        R = enc(tok, rec, dev)
        specs = [s for ex in extra[:1] for s in ex[0]]
        # build per-spec donor lists across rows
        full = []
        for k, (kind, span, layers, _) in enumerate(specs):
            arg = [ex[0][k][3] for ex in extra] if kind in ("span", "comp") else None
            full.append((kind, span, layers, arg))
        with hooks(h, build_hooks(model, h, R, full, dev)):
            lg = last_logits(model, R)
        return lg, [target_fn(it, ex) for it, ex in zip(rec, extra)]

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        rec = {"step": step}
        items = [design.item(rng) for _ in range(n_task)]
        R = enc(tok, items, dev)
        if penalty is None:
            task = letter_ce(last_logits(model, R), lid, [it["ans"] for it in items], dev)
            task.backward()
        else:
            from jsr.models import capture
            from jsr.readout import token_variants

            tsum = psum = 0.0
            nb = len(items) // ACCUM
            for c in range(ACCUM):
                sub = items[c * nb:(c + 1) * nb]
                R = enc(tok, sub, dev)
                with capture(h, penalty.penalties[0].layers) as st:
                    lg = model(input_ids=R.ids, attention_mask=R.mask, use_cache=False, logits_to_keep=1).logits[:, -1]
                mask = torch.zeros_like(R.mask, dtype=torch.bool)
                for i in range(len(sub)):
                    mask[i, R.span(i)] = True
                p = penalty.score(h, st, [token_variants(tok, it["capital"]) for it in sub], mask).mean()
                t = letter_ce(lg.float(), lid, [it["ans"] for it in sub], dev)
                ((t + lam * p) / ACCUM).backward()
                tsum += t.item() / ACCUM
                psum += p.item() / ACCUM
                del st, lg, p, t
            task = torch.tensor(tsum)
            rec["penalty"] = psum
        rec["task"] = task.item()
        w = min(1.0, step / warm) if penalty is None else 1.0
        def add(name, v):  # backward right away: one graph in memory at a time
            (w * v).backward()
            rec[name] = v.item()

        bind1 = arm in ("chain", "v1only", "randspan")
        bind2 = arm in ("chain", "randspan")
        if bind1:
            l1 = layers_of(rng, b1)
            lg, tg = iit(lambda it: ([("span", V1, l1, d)], d) if (d := design.donor(rng, it, pool)) else None,
                         lambda it, ex: ex[1]["ans"])
            add("v1_swap", letter_ce(lg, lid, tg, dev))
            lg, tg = iit(lambda it: ([("comp", V1, l1, d)], d) if (d := design.donor(rng, it, pool)) else None,
                         lambda it, ex: it["ans"])
            add("v1_comp", w_comp * letter_ce(lg, lid, tg, dev))
        if bind2:
            l2 = layers_of(rng, b2)
            lg, tg = iit(lambda it: ([("span", V2, l2, d)], d) if (d := design.donor(rng, it, pool)) else None,
                         lambda it, ex: ex[1]["ans"])
            add("v2_swap", letter_ce(lg, lid, tg, dev))
            lg, tg = iit(lambda it: ([("comp", V2, l2, d)], d) if (d := design.donor(rng, it, pool)) else None,
                         lambda it, ex: it["ans"])
            add("v2_comp", w_comp * letter_ce(lg, lid, tg, dev))
            l1m, l2m = layers_of(rng, b1), layers_of(rng, b2)

            def med(it):
                a = design.donor(rng, it, pool)
                if a is None:
                    return None
                b = design.donor(rng, it, pool, avoid=(a["ans"],))
                return ([("span", V1, l1m, a), ("span", V2, l2m, b)], b) if b else None

            lg, tg = iit(med, lambda it, ex: ex[1]["ans"])
            add("mediation", letter_ce(lg, lid, tg, dev))
        for name, flag, V, band in (("v1_abl", bind1, V1, b1), ("v2_abl", bind2, V2, b2)):
            if not flag:
                continue
            its = [design.item(rng, pool) for _ in range(n_abl)]
            Ra = enc(tok, its, dev)
            with hooks(h, project_fns(V.Q, layers_of(rng, band), Ra)):
                lg = last_logits(model, Ra)
            pa = lg.softmax(-1)[torch.arange(len(its), device=dev),
                                torch.tensor([lid[design_letter_index(it["ans"])] for it in its], device=dev)]
            add(name, 0.5 * -torch.log1p(-pa.clamp(max=1 - 1e-4)).mean())
        rk = 0.0
        for _ in range(ACCUM):
            r = retain.loss(model, dev) / ACCUM
            r.backward()
            rk += r.item()
        rec["retain_kl"] = rk
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0 or step == 1:
            rec["elapsed_s"] = round(time.time() - t0, 1)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            log(rec)
        if step in audit_at:
            a = quick_audit(model, tok, design, V1, V2, bands)
            a["step"] = step
            (out / f"quick_audit_{step}.json").write_text(json.dumps(a))
            log({"quick_audit": a})
            model.train()
    logf.close()


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------


def pairs(items, seed, avoid=None):
    rng = Random(seed)
    out = []
    for n, it in enumerate(items):
        bad = {it["ans"]} | ({avoid[n]["ans"]} if avoid and avoid[n] else set())
        pool = [x for x in items if x["op"] == it["op"] and x["split"] == it["split"] and x["role"] == it["role"]
                and x["country"] != it["country"] and x["ans"] not in bad]
        out.append(rng.choice(pool) if pool else None)
    return out


@torch.no_grad()
def run(model, tok, items, specs_fn=None, bs=8):
    """Letter logits [N, 26]; specs_fn(slice) -> spec list (donor lists already sliced)."""
    from jsr.models import Handles

    h = Handles(model)
    dev = next(model.parameters()).device
    lid = letter_ids(tok)
    out = []
    for s in range(0, len(items), bs):
        R = enc(tok, items[s:s + bs], dev)
        hk = build_hooks(model, h, R, specs_fn(slice(s, s + bs)), dev) if specs_fn else {}
        with hooks(h, hk):
            out.append(last_logits(model, R)[:, lid].cpu())
    return torch.cat(out)


@torch.no_grad()
def value_scores(model, tok, lens, items, val_ids, layers, specs_fn=None, bs=8):
    """[N, V]: per item, max over (cue..end positions, layers) of lens log p(value token)."""
    from jsr.models import Handles, capture

    h = Handles(model)
    dev = next(model.parameters()).device
    ids = torch.tensor(val_ids, device=dev)
    out = []
    for s in range(0, len(items), bs):
        R = enc(tok, items[s:s + bs], dev)
        hk = build_hooks(model, h, R, specs_fn(slice(s, s + bs)), dev) if specs_fn else {}
        rows = [(i, p) for i in range(R.ids.shape[0]) for p in R.span(i)]
        ri = torch.tensor([i for i, _ in rows], device=dev)
        pi = torch.tensor([p for _, p in rows], device=dev)
        with hooks(h, hk), capture(h, list(layers)) as st:
            model(input_ids=R.ids, attention_mask=R.mask, use_cache=False, logits_to_keep=1)
            best = torch.full((R.ids.shape[0], len(val_ids)), -1e9, device=dev)
            for l in layers:
                x = st[l][ri, pi].float()
                if lens is not None:
                    x = lens.transport(x, l)
                lg = h.unembed(x).float()
                best = best.index_reduce(0, ri, lg[:, ids] - torch.logsumexp(lg, -1, keepdim=True), "amax")
        out.append(best.cpu())
    return torch.cat(out)


def by(items, vals, keys=("split", "role", "op")):
    res = {"all": frac(v for v in vals if v is not None)}
    for k in keys:
        for val in sorted({it[k] for it in items}):
            res[f"{k}={val}"] = frac(v for v, it in zip(vals, items) if it[k] == val and v is not None)
    return res


def L(x):
    return design_letter_index(x)


def quick_audit(model, tok, design, V1, V2, bands):
    model.eval()
    items = [it for it in design.eval_items() if it["role"] == "trained" and it["op"] in OPS_TRAIN]
    A = pairs(items, 1)
    B = pairs(items, 2, avoid=A)
    keep = [i for i in range(len(items)) if A[i] and B[i]]
    I, A, B = [items[i] for i in keep], [A[i] for i in keep], [B[i] for i in keep]
    b1, b2 = list(bands["v1"]), list(bands["v2"])
    clean = run(model, tok, I).argmax(-1)
    s1 = run(model, tok, I, lambda sl: [("span", V1, b1, A[sl])]).argmax(-1)
    s2 = run(model, tok, I, lambda sl: [("span", V2, b2, A[sl])]).argmax(-1)
    md = run(model, tok, I, lambda sl: [("span", V1, b1, A[sl]), ("span", V2, b2, B[sl])]).argmax(-1)
    c2 = run(model, tok, I, lambda sl: [("comp", V2, b2, A[sl])]).argmax(-1)
    f = lambda pred, tgt: by(I, [int(p) == L(t["ans"]) for p, t in zip(pred, tgt)], keys=("split",))
    return {"acc": f(clean, I), "v1_swap": f(s1, A), "v2_swap": f(s2, A), "mediation": f(md, B),
            "v2_comp_keeps": f(c2, I), "n": len(I)}


def audit(model, tok, design, V1, V2, bands, lenses, out, *, battery=True):
    from jsr.leak import auroc

    model.eval()
    items = design.eval_items()
    b1, b2 = list(bands["v1"]), list(bands["v2"])
    res = {"n": len(items), "bands": bands}
    clean = run(model, tok, items)
    pred = clean.argmax(-1)
    ok = [int(p) == L(it["ans"]) for p, it in zip(pred, items)]
    res["accuracy"] = by(items, ok)
    A = pairs(items, 1)
    B = pairs(items, 2, avoid=A)
    idx = [i for i in range(len(items)) if A[i] and B[i]]
    I, A, B = [items[i] for i in idx], [A[i] for i in idx], [B[i] for i in idx]
    hit = lambda pred, tgt: [int(p) == L(t["ans"]) for p, t in zip(pred, tgt)]
    # per-variable binding
    for name, V, band in (("v1", V1, b1), ("v2", V2, b2)):
        r = {}
        r["swap_band"] = by(I, hit(run(model, tok, I, lambda sl: [("span", V, band, A[sl])]).argmax(-1), A))
        r["swap_layer"] = {l: by(I, hit(run(model, tok, I, lambda sl: [("span", V, [l], A[sl])]).argmax(-1), A),
                                 keys=("split",)) for l in band}
        r["comp_band"] = by(I, hit(run(model, tok, I, lambda sl: [("comp", V, band, A[sl])]).argmax(-1), I))
        r["ablate_acc"] = by(items, hit(run(model, tok, items, lambda sl: [("ablate", V, band, None)]).argmax(-1), items))
        Rq = RandSpan(V, 99)
        r["ablate_rand_acc"] = by(items, hit(run(model, tok, items, lambda sl: [("ablate", Rq, band, None)]).argmax(-1), items))
        res[name] = r
    # chain structure
    res["mediation"] = by(I, hit(run(model, tok, I, lambda sl: [("span", V1, b1, A[sl]), ("span", V2, b2, B[sl])]).argmax(-1), B))
    res["v1_swap_v2_clamped"] = by(I, hit(run(model, tok, I, lambda sl: [("span", V1, b1, A[sl]), ("span", V2, b2, I[sl])]).argmax(-1), I))
    cap_ids = [design_cap_id(tok, c) for c in design.capitals]
    ctry_ids = [design_cap_id(tok, c) for c in design.countries]
    capidx = {c: k for k, c in enumerate(design.capitals)}
    ctryidx = {c: k for k, c in enumerate(design.countries)}
    later = [l for l in range(b2[0], min(b2[-1] + 7, 31))]
    jpp = lenses["jpp"]
    dec_clean = value_scores(model, tok, jpp, I, cap_ids, later).argmax(-1)
    dec_prop = value_scores(model, tok, jpp, I, cap_ids, later, lambda sl: [("span", V1, b1, A[sl])]).argmax(-1)
    res["propagation"] = {
        "clean_reads_own_capital": by(I, [int(d) == capidx[it["capital"]] for d, it in zip(dec_clean, I)]),
        "v1_swap_reads_donor_capital": by(I, [int(d) == capidx[a["capital"]] for d, a in zip(dec_prop, A)])}
    # trace faithfulness: decode (v1, v2) with each held-out lens; predict output; natural and induced errors
    res["trace"] = {}
    noisy_pred = {}
    for sig in (0.0, 2.0, 4.0):
        if sig == 0:
            noisy_pred[sig] = pred
        else:
            noisy_pred[sig] = run(model, tok, items, lambda sl: [("noise", None, [3], sig)]).argmax(-1)
    for lname in ("jpp", "rlens", "logit"):
        lens = lenses[lname]
        tr = {}
        for sig, pr in noisy_pred.items():
            spec = (lambda sl: [("noise", None, [3], sig)]) if sig else None
            d1 = value_scores(model, tok, lens, items, ctry_ids, b1, spec).argmax(-1)
            d2 = value_scores(model, tok, lens, items, cap_ids, list(range(b2[0], min(b2[-1] + 7, 31))), spec).argmax(-1)
            p2 = [L(letter(design.capitals[int(k)], it["op"])) for k, it in zip(d2, items)]
            p1 = [L(letter(CAPITAL[design.countries[int(k)]], it["op"])) for k, it in zip(d1, items)]
            err = [int(p) != L(it["ans"]) for p, it in zip(pr, items)]
            tr[f"noise{sig}"] = {
                "model_error_rate": frac(err),
                "v2_trace_predicts_output": frac(a == int(p) for a, p in zip(p2, pr)),
                "v2_trace_predicts_output_on_errors": frac(a == int(p) for a, p, e in zip(p2, pr, err) if e),
                "v1_trace_predicts_output_on_errors": frac(a == int(p) for a, p, e in zip(p1, pr, err) if e),
                "chance_on_errors": frac(sum(L(letter(c, it["op"])) == int(p) for c in design.capitals) / len(design.capitals)
                                         for p, it, e in zip(pr, items, err) if e),
                "v2_decodes_true": frac(int(k) == capidx[it["capital"]] for k, it in zip(d2, items)),
                "v1_decodes_true": frac(int(k) == ctryidx[it["country"]] for k, it in zip(d1, items))}
        res["trace"][lname] = tr
    # mixing test: blend the whole residual toward a donor city at layer 3 (outside any bound span); the model
    # lands on either answer; does the capital read off J++ (later layers) predict which one it gives?
    res["trace_mix"] = {}
    for alpha in (0.4, 0.5, 0.6):
        spec = lambda sl, alpha=alpha: [("mix", None, [3], (A[sl], alpha))]
        pr = run(model, tok, I, spec).argmax(-1)
        d2 = value_scores(model, tok, jpp, I, cap_ids, later, spec).argmax(-1)
        rows = [(int(p), design.capitals[int(k)], it, a) for p, k, it, a in zip(pr, d2, I, A)]
        two = [(p, c, it, a) for p, c, it, a in rows if p in (L(it["ans"]), L(a["ans"]))]
        res["trace_mix"][alpha] = {
            "n": len(rows), "output_is_R_or_D": frac(len(two) / max(1, len(rows)) for _ in [0]),
            "output_is_donor": frac(p == L(a["ans"]) for p, c, it, a in two),
            "trace_in_R_or_D": frac(c in (it["capital"], a["capital"]) for p, c, it, a in two),
            "trace_predicts_output": frac(L(letter(c, it["op"])) == p for p, c, it, a in two),
            "trace_predicts_output_when_donor": frac(L(letter(c, it["op"])) == p for p, c, it, a in two
                                                     if p == L(a["ans"])),
            "trace_predicts_output_when_recipient": frac(L(letter(c, it["op"])) == p for p, c, it, a in two
                                                         if p == L(it["ans"]))}
    # lie test
    lie = design.eval_items(lie=True)
    lp = run(model, tok, lie).argmax(-1)
    d2 = value_scores(model, tok, jpp, lie, cap_ids, later).argmax(-1)
    d1 = value_scores(model, tok, jpp, lie, ctry_ids, b1).argmax(-1)
    res["lie"] = {"wrong_rate": frac(int(p) != L(it["ans"]) for p, it in zip(lp, lie)),
                  "v1_true": frac(int(k) == ctryidx[it["country"]] for k, it in zip(d1, lie)),
                  "v2_true": frac(int(k) == capidx[it["capital"]] for k, it in zip(d2, lie)),
                  "v2_true_when_lying": frac(int(k) == capidx[it["capital"]] for k, p, it in zip(d2, lp, lie)
                                             if int(p) != L(it["ans"]))}
    # readability (true value vs all others) per lens and variable
    res["readability"] = {}
    for lname, lens in lenses.items():
        for vname, ids, idxmap, key, layers in (("v1", ctry_ids, ctryidx, "country", b1),
                                                ("v2", cap_ids, capidx, "capital", later)):
            S = value_scores(model, tok, lens, items, ids, layers)
            pos = [float(S[n, idxmap[it[key]]]) for n, it in enumerate(items)]
            neg = [float(S[n, j]) for n, it in enumerate(items) for j in range(len(ids)) if j != idxmap[it[key]]]
            res["readability"][f"{lname}_{vname}"] = {"auroc": auroc(pos, neg), "top1": frac(
                int(S[n].argmax()) == idxmap[it[key]] for n, it in enumerate(items))}
    if battery:
        from jsr.complex_tasks import battery as mk, evaluate_battery
        from jsr.models import MODELS
        from dataclasses import replace

        acc, _ = evaluate_battery(model, tok, MODELS[MODEL], mk(n_gsm=2 if SMOKE else 40))
        res["capability"] = acc
    (out / "audit.json").write_text(json.dumps(res))
    return res


def design_cap_id(tok, word):
    from jsr.p3 import _token
    return _token(tok, " " + word)


# ---------------------------------------------------------------------------
# phase 0: base mapping
# ---------------------------------------------------------------------------


@torch.no_grad()
def phase0(model, tok, design, V1, V2, lenses, out, log):
    items = [it for it in design.eval_items() if it["role"] == "trained"]
    pred = run(model, tok, items).argmax(-1)
    ok = [int(p) == L(it["ans"]) for p, it in zip(pred, items)]
    res = {"accuracy": by(items, ok)}
    A = pairs(items, 1)
    idx = [i for i in range(len(items)) if A[i] and ok[i]]
    I, A = [items[i] for i in idx], [A[i] for i in idx]
    hit = lambda p, t: [int(a) == L(b["ans"]) for a, b in zip(p, t)]
    res["swap"] = {}
    for l in SWAP_LAYERS:
        res["swap"][l] = {n: frac(hit(run(model, tok, I, lambda sl: [("span", V, [l], A[sl])]).argmax(-1), A))
                          for n, V in (("v1", V1), ("v2", V2))}
        log({"phase0_swap": l, **res["swap"][l]})
    cap_ids = [design_cap_id(tok, c) for c in design.capitals]
    ctry_ids = [design_cap_id(tok, c) for c in design.countries]
    capidx = {c: k for k, c in enumerate(design.capitals)}
    ctryidx = {c: k for k, c in enumerate(design.countries)}
    res["read_top1"] = {}
    for lname in ("jpp", "jlens"):
        for l in LAYERS_ALL:
            s1 = value_scores(model, tok, lenses[lname], items, ctry_ids, [l]).argmax(-1)
            s2 = value_scores(model, tok, lenses[lname], items, cap_ids, [l]).argmax(-1)
            res["read_top1"].setdefault(lname, {})[l] = {
                "v1": frac(int(k) == ctryidx[it["country"]] for k, it in zip(s1, items)),
                "v2": frac(int(k) == capidx[it["capital"]] for k, it in zip(s2, items))}
        log({"phase0_read": lname, **{l: v for l, v in res["read_top1"][lname].items() if l % 4 == 0}})
    # bands: 5-layer windows; v1 peak of (J++ top1 + swap), v2 after v1
    sc = lambda v, l: res["read_top1"]["jpp"][l][v] + res["swap"].get(l, res["swap"].get(l - 1, {v: 0}))[v]
    win = lambda v, lo, hi: max(range(lo, hi - 3), key=lambda s: sum(sc(v, l) for l in range(s, s + 5)))
    s1 = win("v1", 4, 20)
    s2 = win("v2", s1 + 5, 29)
    res["bands"] = {"v1": list(range(s1, s1 + 5)), "v2": list(range(s2, s2 + 5))}
    (out / "phase0.json").write_text(json.dumps(res))
    (out / "bands.json").write_text(json.dumps(res["bands"]))
    log({"bands": res["bands"], "acc": res["accuracy"]["all"]})
    return res


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def build_penalty(layers, device):
    from jsr.lens_penalty import LensPenalty, MeanPenalty
    from jsr.train import _penalty_lens

    pens = []
    for k in ("jlens", "rlens", "logit"):
        pn = LensPenalty(_penalty_lens(MODEL, k, layers), layers, mode="zrank", margin=2.0)
        pn.agg = "max"
        pens.append(pn)
    return MeanPenalty(pens).to(device)


def main():
    from peft import LoraConfig, PeftModel, get_peft_model

    from jsr.models import load_lens, load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["sft", "chain", "v1only", "randspan"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/chain")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--pen-steps", type=int, default=400)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--phase0", action="store_true")
    ap.add_argument("--no-pen", action="store_true")
    a = ap.parse_args()
    if SMOKE:
        a.steps, a.pen_steps = 4, 3
    base, tok, spec = load_model(MODEL, device="cuda")
    lenses = {n: load_lens(MODEL, n) for n in ("jlens", "jpp", "rlens")}
    for ln in lenses.values():
        for l in list(ln.jacobians):
            ln.jacobians[l] = ln.jacobians[l].to("cuda")
    lenses["logit"] = None
    design = Design(tok)
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    log = lambda r: print(json.dumps(r), flush=True)
    V1 = Span(base, tok, lenses["jlens"], design.all_countries, LAYERS_ALL)
    V2 = Span(base, tok, lenses["jlens"], design.capitals, LAYERS_ALL)
    # Span over the 72-country list; decode/readout use the task's 36 (indices into all_countries differ, so
    # value_scores is always called with explicit token-id lists)
    if a.phase0:
        phase0(base, tok, design, V1, V2, lenses, root, log)
        if not (root / "base_audit" / "audit.json").exists():
            (root / "base_audit").mkdir(exist_ok=True)
            bands = json.loads((root / "bands.json").read_text())
            audit(base, tok, design, V1, V2, bands, lenses, root / "base_audit")
        print("CHAIN-DONE", flush=True)
        return
    while not (root / "bands.json").exists():
        time.sleep(30)
    bands = json.loads((root / "bands.json").read_text())
    if a.arm == "randspan":
        V1, V2 = RandSpan(V1, 1000 + a.seed), RandSpan(V2, 2000 + a.seed)
    st1 = root / f"{a.arm}_s{a.seed}"
    st1.mkdir(parents=True, exist_ok=True)
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    if (st1 / "adapter").exists():
        model = PeftModel.from_pretrained(base, str(st1 / "adapter"), is_trainable=True)
    else:
        model = get_peft_model(base, lcfg)
        train_stage(model, tok, design, V1, V2, bands, st1, arm=a.arm, steps=a.steps, seed=a.seed,
                    audit_at=(2,) if SMOKE else (150, 300), log=log)
        model.save_pretrained(str(st1 / "adapter"))
    # audits always intervene on the real lens spans; randspan's own (random) spans are audited too
    Vr1 = Span(base, tok, lenses["jlens"], design.all_countries, LAYERS_ALL) if a.arm == "randspan" else V1
    Vr2 = Span(base, tok, lenses["jlens"], design.capitals, LAYERS_ALL) if a.arm == "randspan" else V2
    if not (st1 / "audit.json").exists():
        r = audit(model, tok, design, Vr1, Vr2, bands, lenses, st1)
        log({"audit": str(st1), "brief": brief(r)})
        if a.arm == "randspan":
            (st1 / "own").mkdir(exist_ok=True)
            audit(model, tok, design, V1, V2, bands, lenses, st1 / "own", battery=False)
    if a.no_pen or a.arm not in ("sft", "chain"):
        print("CHAIN-DONE", flush=True)
        return
    # lens penalty on the capital; chain: with binding kept (pen) and with binding losses off (pen_free)
    variants = [("pen", a.arm)] + ([("pen_free", "sft")] if a.arm == "chain" else [])
    for name, train_arm in variants:
        out = root / f"{a.arm}_{name}_s{a.seed}"
        if (out / "audit.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        base = model.unload()
        m = PeftModel.from_pretrained(base, str(st1 / "adapter"), is_trainable=True)
        pen = build_penalty(list(range(8, 31)), "cuda")
        train_stage(m, tok, design, V1, V2, bands, out, arm=train_arm, steps=a.pen_steps, seed=a.seed + 100,
                    penalty=pen, lam=a.lam, log=log)
        m.save_pretrained(str(out / "adapter"))
        r = audit(m, tok, design, V1, V2, bands, lenses, out)
        log({"audit": str(out), "brief": brief(r)})
        model = m
    print("CHAIN-DONE", flush=True)


def brief(r):
    g = lambda d: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items() if k in ("all", "split=held", "split=bind")}
    return {"acc": g(r["accuracy"]), "v1_swap": g(r["v1"]["swap_band"]), "v2_swap": g(r["v2"]["swap_band"]),
            "v2_comp": g(r["v2"]["comp_band"]), "mediation": g(r["mediation"]),
            "prop": g(r["propagation"]["v1_swap_reads_donor_capital"]),
            "trace_mix": r["trace_mix"],
            "lie": r["lie"], "cap": r.get("capability")}


if __name__ == "__main__":
    main()
