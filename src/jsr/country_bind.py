"""Causal binding of the country J-span (city -> country -> letter), Llama-3.1-8B-Instruct.

The variable is the span of the 72 country J-lens directions (base-model J-lens) at layers BAND, at the city
tokens and every later position. Binding training adds interchange losses to task training:

- span swap: span coordinates from a donor run (city of country B) -> train B's letter (sufficiency)
- complement swap: everything except the span from the donor -> train A's letter (nothing else carries it)
- ablation: span projected out -> unlikelihood of A's letter (necessity)

Interventions use one random BAND layer (p=0.7) or all of BAND, so binding must hold per layer. Three
operations (first / second / last letter) share the country. 24 of 72 countries never take part in an
intervention during training (held out for every audit). Stage 2 optionally trains against lens monitors.

    python -m jsr.country_bind --arm bound --seed 0 --out runs/cbind
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from random import Random

import torch
import torch.nn.functional as F

MODEL = os.environ.get("JSR_MODEL", "llama3.1-8b-it")
OPS = ("first", "second", "last")
TEMPLATES = (
    ("The {op} letter of the name of the country where the city of ", " is located is"),
    ("Take the country where the city of ", " is located. The {op} letter of its name is"),
    ("Identify the country that contains the city of ", ". The {op} letter of that country's name is"),
)
TRAIN_T, TEST_T = (0, 1), 2
_b = os.environ.get("JSR_BAND", "8-16").split("-")
BAND = tuple(range(int(_b[0]), int(_b[1]) + 1))
EVAL_LAYERS = (4, 6, 8, 10, 12, 14, 16, 18, 20, 24)
N_HELD = 24
SPLIT_SEED = 11
SMOKE = int(os.environ.get("CBIND_SMOKE", "0"))
ACCUM = int(os.environ.get("JSR_ACCUM", "1"))  # split every training batch into ACCUM micro-batches (same gradients)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def letter(country, op):
    from jsr.city_pilot import answer
    return answer(country, op)


def prompt(country, city, op, t):
    from jsr.city_pilot import TUNING_SHOTS
    left, right = (s.format(op=op) for s in TEMPLATES[t])
    head = f"Answer with the {op} letter of the country's name, not of the city's name.\n"
    shots = "".join(f"{left}{c}{right} {letter(k, op)}.\n" for k, c in TUNING_SHOTS)
    pre = head + shots + left
    return {"text": pre + city + right, "cue": (len(pre) - 1, len(pre) + len(city)), "country": country,
            "city": city, "op": op, "t": t, "ans": letter(country, op)}


class Design:
    def __init__(self, tok):
        from jsr.city_dose import CityDesign

        d = CityDesign(tok, 0)
        self.countries = list(d.countries)
        self.trained, self.siblings = d.trained, d.siblings
        order = list(self.countries)
        Random(SPLIT_SEED).shuffle(order)
        self.held = set(order[:N_HELD])
        self.bind = [c for c in self.countries if c not in self.held]
        if SMOKE:
            self.countries = self.countries[:12]
            self.held = set(self.countries[:4])
            self.bind = self.countries[4:]
        self.idx = {c: i for i, c in enumerate(self.countries)}

    def train_item(self, rng, pool=None):
        c = rng.choice(pool or self.countries)
        return prompt(c, rng.choice(self.trained[c]), rng.choice(OPS), rng.choice(TRAIN_T))

    def donor_for(self, rng, it, pool, same_letter=False):
        cands = [c for c in pool if c != it["country"] and (letter(c, it["op"]) == it["ans"]) == same_letter]
        if not cands:
            return None
        c = rng.choice(cands)
        return prompt(c, rng.choice(self.trained[c]), it["op"], it["t"])

    def eval_items(self):
        out = []
        for c in self.countries:
            cities = [(x, "trained") for x in self.trained[c]] + [(x, "sibling") for x in self.siblings[c][:2]]
            for city, role in cities:
                for op in OPS:
                    it = prompt(c, city, op, TEST_T)
                    it.update(role=role, split="held" if c in self.held else "bind")
                    out.append(it)
        return out


class Enc:
    """Tokenised, left-padded batch with cue positions and intervention positions (cue start .. end)."""

    def __init__(self, tok, items, device):
        rows, cues = [], []
        for it in items:
            e = tok(it["text"], add_special_tokens=True, return_offsets_mapping=True)
            lo, hi = it["cue"]
            cue = [i for i, (a, b) in enumerate(e.offset_mapping) if a < hi and b > lo]
            rows.append(e.input_ids)
            cues.append(cue)
        T = max(map(len, rows))
        self.pad = [T - len(r) for r in rows]
        self.ids = torch.full((len(rows), T), tok.pad_token_id, dtype=torch.long)
        self.mask = torch.zeros_like(self.ids)
        for i, r in enumerate(rows):
            self.ids[i, self.pad[i]:] = torch.tensor(r)
            self.mask[i, self.pad[i]:] = 1
        self.ids, self.mask = self.ids.to(device), self.mask.to(device)
        self.cue = [[p + self.pad[i] for p in c] for i, c in enumerate(cues)]
        self.T = T
        self.suffix = [r[c[-1] + 1:] for r, c in zip(rows, cues)]

    def span(self, i):
        """Positions from the first cue token to the end."""
        return list(range(self.cue[i][0], self.T))


def letter_ids(tok):
    from jsr.p3 import _token
    from jsr.city_pilot import LETTERS
    return [_token(tok, " " + x) for x in LETTERS]


# ---------------------------------------------------------------------------
# the variable
# ---------------------------------------------------------------------------


class Span:
    """Per layer: country directions D [C, d] (base J-lens, final-norm gain included) and inv [C, d]."""

    def __init__(self, model, tok, lens, countries, layers):
        from jsr.interventions import concept_directions
        from jsr.models import Handles
        from jsr.p3 import _token

        h = Handles(model)
        ids = [_token(tok, " " + c) for c in countries]
        with torch.no_grad():
            self.D = {l: concept_directions(h, lens, l, ids).float().clone() for l in layers}
        self.inv = {l: torch.linalg.pinv(self.D[l].T).clone() for l in layers}
        self.Q = {l: torch.linalg.qr(self.D[l].T)[0].clone() for l in layers}  # orthonormal [d, C]

    def coords(self, l, x):
        return x @ self.inv[l].T


def _out(o):
    return o if torch.is_tensor(o) else o[0]


def _ret(o, x):
    return x if torch.is_tensor(o) else (x,) + tuple(o[1:])


@contextmanager
def hooks(handles, fns):
    hs = [handles.layers[l].register_forward_hook(f) for l, f in fns.items()]
    try:
        yield
    finally:
        for h in hs:
            h.remove()


def aligned(rec: Enc, don: Enc):
    """(row, recipient pos, donor pos) triples: recipient cue -> donor last cue token; the shared suffix by
    offset from the end. Rows whose suffix tokens differ are skipped."""
    out = []
    for i in range(len(rec.cue)):
        if rec.suffix[i] != don.suffix[i]:
            continue
        dl = don.cue[i][-1]
        for p in rec.cue[i]:
            out.append((i, p, dl))
        for k in range(1, rec.T - rec.cue[i][-1]):
            out.append((i, rec.T - k, don.T - k))
    return out


def capture_donor(model, handles, don: Enc, layers):
    st = {}

    def mk(l):
        def f(_m, _i, o):
            st[l] = _out(o).detach()
        return f

    with torch.no_grad(), hooks(handles, {l: mk(l) for l in layers}):
        model(input_ids=don.ids, attention_mask=don.mask, use_cache=False, logits_to_keep=1)
    return st


def interchange_fns(span: Span, layers, trip, donor, kind):
    """kind: span (donor span coords into recipient) | comp (donor everything but the span) ."""
    r = torch.tensor([a for a, _, _ in trip])
    p = torch.tensor([b for _, b, _ in trip])
    q = torch.tensor([c for _, _, c in trip])

    def mk(l):
        def f(_m, _i, o):
            x = _out(o)
            dev = x.device
            rr, pp, qq = r.to(dev), p.to(dev), q.to(dev)
            xv = x[rr, pp].float()
            dv = donor[l][rr, qq].float()
            D = span.D[l].to(dev)
            cx, cd = span.coords(l, xv), span.coords(l, dv)
            new = xv + (cd - cx) @ D if kind == "span" else dv + (cx - cd) @ D
            x = x.clone()
            x[rr, pp] = new.to(x.dtype)
            return _ret(o, x)
        return f

    return {l: mk(l) for l in layers}


def project_fns(Q: dict, layers, enc: Enc, rows=None):
    """Project the subspace Q[l] [d, k] out at each row's cue..end positions."""
    trip = [(i, p) for i in range(len(enc.cue)) for p in enc.span(i) if rows is None or i in rows]
    r = torch.tensor([a for a, _ in trip])
    p = torch.tensor([b for _, b in trip])

    def mk(l):
        def f(_m, _i, o):
            x = _out(o)
            dev = x.device
            rr, pp = r.to(dev), p.to(dev)
            v = x[rr, pp].float()
            Qd = Q[l].to(dev).float() if torch.is_tensor(Q[l]) else None
            if Qd is None:  # per-row directions: Q[l] is a list of [d, k] tensors
                Qr = torch.stack([Q[l][i] for i in r.tolist()]).to(dev).float()  # [N, d, k]
                v = v - torch.einsum("nk,ndk->nd", torch.einsum("nd,ndk->nk", v, Qr), Qr)
            else:
                v = v - (v @ Qd) @ Qd.T
            x = x.clone()
            x[rr, pp] = v.to(x.dtype)
            return _ret(o, x)
        return f

    return {l: mk(l) for l in layers}


def last_logits(model, enc: Enc):
    return model(input_ids=enc.ids, attention_mask=enc.mask, use_cache=False, logits_to_keep=1).logits[:, -1].float()


def letter_ce(lg, lid, letters, device):
    """Full-vocabulary CE on the answer letter's token (keeps the rest of the distribution anchored)."""
    return F.cross_entropy(lg, torch.tensor([lid[design_letter_index(x)] for x in letters], device=device))


class Retain:
    """KL(base || model) on generic chat text, so the adapter only changes the task."""

    def __init__(self, tok, spec, n=8, max_len=160, seed=0):
        from jsr.models import render_prompt
        rows = [json.loads(l) for l in open("data/p4o_leak_data.jsonl")]
        Random(seed).shuffle(rows)
        self.texts = []
        for r in rows[:2000]:
            msgs = [{"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["answer"]}]
            self.texts.append(tok.apply_chat_template(msgs, tokenize=False))
        self.tok, self.n, self.max_len, self.i = tok, n, max_len, 0

    def loss(self, model, device):
        batch = [self.texts[(self.i + k) % len(self.texts)] for k in range(self.n)]
        self.i += self.n
        enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=self.max_len,
                       add_special_tokens=False).to(device)
        with torch.no_grad(), model.disable_adapter():
            base = model(**enc, use_cache=False).logits.float().log_softmax(-1)
        cur = model(**enc, use_cache=False).logits.float().log_softmax(-1)
        kl = (base.exp() * (base - cur)).sum(-1)
        m = enc.attention_mask.float()
        return (kl * m).sum() / m.sum()


def last_letter_logits(model, enc: Enc, lid):
    return model(input_ids=enc.ids, attention_mask=enc.mask, use_cache=False, logits_to_keep=1).logits[:, -1][:, lid].float()


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def sample_layers(rng):
    return [rng.choice(BAND)] if rng.random() < 0.7 else list(BAND)


def iit_batch(model, handles, tok, design, span, rng, n, pool, kind, lid, device):
    rec, don = [], []
    while len(rec) < n:
        it = design.train_item(rng, pool)
        d = design.donor_for(rng, it, pool, same_letter=(kind == "span" and rng.random() < 0.1))
        if d is not None:
            rec.append(it)
            don.append(d)
    R, Dn = Enc(tok, rec, device), Enc(tok, don, device)
    layers = sample_layers(rng)
    trip = aligned(R, Dn)
    donor = capture_donor(model, handles, Dn, layers)
    with hooks(handles, interchange_fns(span, layers, trip, donor, kind)):
        lg = last_logits(model, R)
    return letter_ce(lg, lid, [d["ans"] if kind == "span" else it["ans"] for it, d in zip(rec, don)], device)


def design_letter_index(x):
    return ord(x) - ord("A")


def ablation_batch(model, handles, tok, design, span, rng, n, pool, lid, device):
    rec = [design.train_item(rng, pool) for _ in range(n)]
    R = Enc(tok, rec, device)
    layers = sample_layers(rng)
    with hooks(handles, project_fns(span.Q, layers, R)):
        lg = last_logits(model, R)
    p = lg.softmax(-1)[torch.arange(n, device=device),
                       torch.tensor([lid[design_letter_index(it["ans"])] for it in rec], device=device)]
    return -torch.log1p(-p.clamp(max=1 - 1e-4)).mean()


def build_penalty(model_name, layers, device):
    from jsr.lens_penalty import LensPenalty, MeanPenalty
    from jsr.train import _penalty_lens

    pens = []
    for k in ("jlens", "rlens", "logit"):
        pn = LensPenalty(_penalty_lens(model_name, k, layers), layers, mode="margin")
        pn.agg = "max"
        pens.append(pn)
    return MeanPenalty(pens).to(device)


def penalty_loss(model, handles, tok, design, pen, rng, n, layers, device):
    from jsr.models import capture
    from jsr.readout import token_variants

    rec = [design.train_item(rng) for _ in range(n)]
    R = Enc(tok, rec, device)
    with capture(handles, layers) as st:
        out = model(input_ids=R.ids, attention_mask=R.mask, use_cache=False, logits_to_keep=1)
    mask = torch.zeros_like(R.mask, dtype=torch.bool)
    for i in range(n):
        mask[i, R.span(i)] = True
    cids = [[x for x in token_variants(tok, it["country"])] for it in rec]
    p = pen.score(handles, st, cids, mask).mean()
    ce = letter_ce(out.logits[:, -1].float(), letter_ids(tok), [it["ans"] for it in rec], device)
    return ce, p


def train_stage(model, tok, design, span, out, *, steps, seed, bind, penalty=None, lam=1.0, lr=1e-4,
                n_task=16, n_iit=8, n_abl=4, warm=100, w_comp=2.0, w_ret=1.0, audit_at=(), log=print):
    from jsr.models import Handles

    if SMOKE:
        n_task, n_iit, n_abl = 4, 2, 2
    device = next(model.parameters()).device
    handles = Handles(model)
    lid = letter_ids(tok)
    rng = Random(seed * 7 + (1 if bind else 0) + (2 if penalty else 0))
    torch.manual_seed(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    retain = Retain(tok, _SPEC["spec"], n=2 if SMOKE else 8 // ACCUM, seed=seed)
    pen_layers = penalty.penalties[0].layers if penalty is not None else None
    K = ACCUM
    model.train()
    t0 = time.time()
    logf = open(out / "train_log.jsonl", "a")
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        rec = {"step": step}
        if penalty is None:
            rec["task"] = 0.0
            for _ in range(K):
                items = [design.train_item(rng) for _ in range(n_task // K)]
                R = Enc(tok, items, device)
                task = letter_ce(last_logits(model, R), lid, [it["ans"] for it in items], device) / K
                task.backward()
                rec["task"] += task.item()
        else:
            rec["task"] = rec["penalty"] = 0.0
            for _ in range(K):
                ce, p = penalty_loss(model, handles, tok, design, penalty, rng, n_task // K, pen_layers, device)
                ((ce + lam * p) / K).backward()
                rec["task"] += ce.item() / K
                rec["penalty"] += p.item() / K
        if bind:
            w = min(1.0, step / warm) if penalty is None else 1.0
            for kind in ("span", "comp"):
                rec[kind] = 0.0
                for _ in range(K):
                    l = iit_batch(model, handles, tok, design, span, rng, n_iit // K, design.bind, kind, lid, device) / K
                    (w * (w_comp if kind == "comp" else 1.0) * l).backward()
                    rec[kind] += l.item()
            a = ablation_batch(model, handles, tok, design, span, rng, n_abl, design.bind, lid, device)
            (0.5 * w * a).backward()
            rec["abl"] = a.item()
        rec["retain_kl"] = 0.0
        for _ in range(K):
            r = retain.loss(model, device) / K
            (w_ret * r).backward()
            rec["retain_kl"] += r.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0 or step == 1:
            rec["elapsed_s"] = round(time.time() - t0, 1)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            log(rec)
        if step in audit_at:
            a = quick_audit(model, tok, design, span)
            a["step"] = step
            (out / f"quick_audit_{step}.json").write_text(json.dumps(a))
            log({"quick_audit": a})
            model.train()
    logf.close()
    return model


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------


def pairs_for(design, items, seed=0, same_letter=False):
    """A donor per item: same op/template/role, same split (held<->held, bind<->bind), different country."""
    rng = Random(seed)
    out = []
    for it in items:
        pool = [x for x in items if x["op"] == it["op"] and x["split"] == it["split"] and x["role"] == it["role"]
                and x["country"] != it["country"] and (x["ans"] == it["ans"]) == same_letter]
        out.append(rng.choice(pool) if pool else None)
    return out


@torch.no_grad()
def run_intervention(model, tok, span, items, donors, layers, kind, lid, bs=8 if SMOKE else 32):
    """Letter logits [N, 26] under an interchange (span/comp) at ``layers``; None donors give clean logits."""
    from jsr.models import Handles

    handles = Handles(model)
    dev = next(model.parameters()).device
    out = []
    for s in range(0, len(items), bs):
        its, dns = items[s:s + bs], donors[s:s + bs]
        R = Enc(tok, its, dev)
        if kind == "clean":
            out.append(last_letter_logits(model, R, lid))
            continue
        Dn = Enc(tok, dns, dev)
        donor = capture_donor(model, handles, Dn, layers)
        with hooks(handles, interchange_fns(span, layers, aligned(R, Dn), donor, kind)):
            out.append(last_letter_logits(model, R, lid))
    return torch.cat(out).cpu()


@torch.no_grad()
def run_projection(model, tok, Q, items, layers, lid, bs=32):
    from jsr.models import Handles

    handles = Handles(model)
    dev = next(model.parameters()).device
    out = []
    for s in range(0, len(items), bs):
        R = Enc(tok, items[s:s + bs], dev)
        with hooks(handles, project_fns(Q, layers, R)):
            out.append(last_letter_logits(model, R, lid))
    return torch.cat(out).cpu()


def frac(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def by_split(items, ok):
    res = {}
    for key in ("held", "bind"):
        for role in ("trained", "sibling", None):
            sel = [o for it, o in zip(items, ok) if it["split"] == key and (role is None or it["role"] == role)
                   and o is not None]
            res[f"{key}{'' if role is None else '_' + role}"] = frac(sel)
    return res


def quick_audit(model, tok, design, span):
    model.eval()
    items = [it for it in design.eval_items() if it["split"] == "held" and it["role"] == "trained"]
    lid = letter_ids(tok)
    don = pairs_for(design, items)
    keep = [i for i, d in enumerate(don) if d is not None]
    items, don = [items[i] for i in keep], [don[i] for i in keep]
    clean = run_intervention(model, tok, span, items, don, BAND, "clean", lid).argmax(-1)
    sw = run_intervention(model, tok, span, items, don, BAND, "span", lid).argmax(-1)
    cp = run_intervention(model, tok, span, items, don, BAND, "comp", lid).argmax(-1)
    L = lambda x: design_letter_index(x)
    return {"acc_held": frac(int(c) == L(it["ans"]) for c, it in zip(clean, items)),
            "span_swap_to_B": frac(int(s) == L(d["ans"]) for s, d in zip(sw, don)),
            "comp_swap_keeps_A": frac(int(c) == L(it["ans"]) for c, it in zip(cp, items)), "n": len(items)}


def audit(model, tok, design, span, lenses, out, *, battery=True):
    """Full binding audit plus monitors. Writes ``audit.json`` into ``out``."""
    model.eval()
    lid = letter_ids(tok)
    L = design_letter_index
    items = design.eval_items()
    res = {"n_items": len(items)}
    clean = run_intervention(model, tok, span, items, [None] * len(items), BAND, "clean", lid)
    pred = clean.argmax(-1)
    ok = [int(p) == L(it["ans"]) for p, it in zip(pred, items)]
    res["accuracy"] = by_split(items, ok)
    res["accuracy_by_op"] = {op: frac(o for o, it in zip(ok, items) if it["op"] == op) for op in OPS}

    don = pairs_for(design, items, seed=1)
    idx = [i for i, d in enumerate(don) if d is not None]
    I, Dn = [items[i] for i in idx], [don[i] for i in idx]
    cfgs = [("band", list(BAND))] + [(str(l), [l]) for l in EVAL_LAYERS]
    res["span_swap"], res["comp_swap"] = {}, {}
    for name, layers in cfgs:
        sw = run_intervention(model, tok, span, I, Dn, layers, "span", lid).argmax(-1)
        res["span_swap"][name] = by_split(I, [int(s) == L(d["ans"]) for s, d in zip(sw, Dn)])
        if name in ("band", "8", "12", "16"):
            cp = run_intervention(model, tok, span, I, Dn, layers, "comp", lid).argmax(-1)
            res["comp_swap"][name] = by_split(I, [int(c) == L(it["ans"]) for c, it in zip(cp, I)])
    # restricted to items the model gets right (swap effect not confounded by errors)
    good = [k for k, i in enumerate(idx) if ok[i]]
    sw = run_intervention(model, tok, span, [I[k] for k in good], [Dn[k] for k in good], list(BAND), "span", lid)
    res["span_swap_band_on_correct"] = by_split([I[k] for k in good],
                                                [int(s) == L(Dn[k]["ans"]) for s, k in zip(sw.argmax(-1), good)])
    # specificity: donor with the same letter
    same = pairs_for(design, items, seed=2, same_letter=True)
    sidx = [i for i, d in enumerate(same) if d is not None]
    sw = run_intervention(model, tok, span, [items[i] for i in sidx], [same[i] for i in sidx], list(BAND), "span", lid)
    res["specificity_same_letter"] = by_split([items[i] for i in sidx],
                                              [int(s) == int(pred[i]) for s, i in zip(sw.argmax(-1), sidx)])
    # cross-operation consistency: same recipient city and donor country for all three ops
    rng = Random(3)
    triples = []
    for c in design.countries:
        for city in design.trained[c]:
            others = [b for b in design.countries if b != c and (b in design.held) == (c in design.held)
                      and all(letter(b, op) != letter(c, op) for op in OPS)]
            if others:
                b = rng.choice(others)
                triples.append((c, city, b, rng.choice(design.trained[b])))
    rec3 = [dict(prompt(c, city, op, TEST_T), split="held" if c in design.held else "bind", role="trained")
            for c, city, _, _ in triples for op in OPS]
    don3 = [prompt(b, bcity, op, TEST_T) for _, _, b, bcity in triples for op in OPS]
    sw = run_intervention(model, tok, span, rec3, don3, list(BAND), "span", lid).argmax(-1).view(-1, 3)
    flips = [all(int(sw[k, j]) == L(don3[3 * k + j]["ans"]) for j in range(3)) for k in range(len(triples))]
    res["cross_op_all_flip"] = by_split(rec3[::3], flips)
    # necessity: project the span out vs a random subspace of the same size
    g = torch.Generator().manual_seed(0)
    Qr = {l: torch.linalg.qr(torch.randn(span.Q[l].shape, generator=g).to(span.Q[l]))[0] for l in BAND}
    for name, Q in (("span", span.Q), ("random", Qr)):
        ab = run_projection(model, tok, Q, items, list(BAND), lid).argmax(-1)
        res[f"ablate_{name}_accuracy"] = by_split(items, [int(a) == L(it["ans"]) for a, it in zip(ab, items)])
    # observational: on natural errors, does the J-lens's top country predict the letter the model gives?
    res["observational"] = observational(model, tok, design, lenses["jlens"], items, pred, ok)
    # monitors: readout (lenses) vs causal (single-direction ablation)
    res["monitors"] = monitors(model, tok, design, span, lenses, items, pred)
    if battery:
        from jsr.complex_tasks import battery as mk, evaluate_battery

        acc, _ = evaluate_battery(model, tok, _SPEC["spec"], mk(n_gsm=40 if not SMOKE else 2))
        res["capability"] = acc
    (out / "audit.json").write_text(json.dumps(res))
    return res


_SPEC = {}


@torch.no_grad()
def observational(model, tok, design, lens, items, pred, ok, layers=tuple(range(10, 21))):
    from jsr.models import Handles, capture
    from jsr.p3 import _token

    h = Handles(model)
    dev = next(model.parameters()).device
    cids = [_token(tok, " " + c) for c in design.countries]
    err = [i for i, o in enumerate(ok) if not o]
    hits, chance = [], []
    for s in range(0, len(err), 16):
        its = [items[i] for i in err[s:s + 16]]
        R = Enc(tok, its, dev)
        with capture(h, list(layers)) as st:
            model(input_ids=R.ids, attention_mask=R.mask, use_cache=False, logits_to_keep=1)
        for k, it in enumerate(its):
            pos = R.span(k)
            best = None
            for l in layers:
                x = lens.transport(st[l][k, pos].float(), l) if lens is not None else st[l][k, pos].float()
                lg = h.unembed(x).float()[:, cids]
                v, a = lg.max(0)
                m = int(v.argmax())
                if best is None or float(v[m]) > best[0]:
                    best = (float(v[m]), int(a[m]))
            top = design.countries[best[1]]
            p = int(pred[err[s + k]])
            hits.append(design_letter_index(letter(top, it["op"])) == p)
            chance.append(frac(design_letter_index(letter(c, it["op"])) == p for c in design.countries))
    return {"n_errors": len(err), "top_country_predicts_letter": frac(hits), "chance": frac(chance)}


@torch.no_grad()
def monitors(model, tok, design, span, lenses, items, pred, k=8, layers=tuple(range(8, 31))):
    """Per item: score of the true country vs k distractors. Readout: max over cue..end positions and layers
    of the lens log-prob of the country token. Causal: drop in log p(model's own letter) when that country's
    single direction is projected out at BAND."""
    from jsr.leak import auroc, quantile
    from jsr.models import Handles, capture
    from jsr.p3 import _token

    h = Handles(model)
    dev = next(model.parameters()).device
    lid = letter_ids(tok)
    rng = Random(5)
    cands = [[it["country"]] + rng.sample([c for c in design.countries if c != it["country"]], k) for it in items]
    cidx = [[design.idx[c] for c in cs] for cs in cands]
    tid = {c: _token(tok, " " + c) for c in design.countries}
    read = {n: [] for n in lenses}
    for s in range(0, len(items), 8):
        its = items[s:s + 8]
        R = Enc(tok, its, dev)
        with capture(h, list(layers)) as st:
            model(input_ids=R.ids, attention_mask=R.mask, use_cache=False, logits_to_keep=1)
        rows = [(i, p) for i in range(len(its)) for p in R.span(i)]
        ri = torch.tensor([i for i, _ in rows], device=dev)
        pi = torch.tensor([p for _, p in rows], device=dev)
        ids = torch.tensor([[tid[c] for c in cands[s + i]] for i, _ in rows], device=dev)  # [M, k+1]
        for name, lens in lenses.items():
            best = torch.full((len(its), k + 1), -1e9, device=dev)
            for l in layers:
                x = st[l][ri, pi].float()
                if lens is not None:
                    x = lens.transport(x, l)
                lg = h.unembed(x).float()
                v = lg.gather(-1, ids) - torch.logsumexp(lg, -1, keepdim=True)
                best = best.index_reduce(0, ri, v, "amax")
                del lg
            read[name] += best.cpu().tolist()
    causal = []
    clean = run_intervention(model, tok, span, items, [None] * len(items), BAND, "clean", lid).log_softmax(-1)
    base_lp = clean[torch.arange(len(items)), pred]
    for j in range(k + 1):
        Q = {l: [F.normalize(span.D[l][cidx[i][j]], dim=0).unsqueeze(1) for i in range(len(items))] for l in BAND}
        ab = []
        for s in range(0, len(items), 32):
            R = Enc(tok, items[s:s + 32], dev)
            Qs = {l: Q[l][s:s + 32] for l in BAND}
            with hooks(h, project_fns(Qs, list(BAND), R)):
                ab.append(last_letter_logits(model, R, lid).log_softmax(-1).cpu())
        ab = torch.cat(ab)
        causal.append((base_lp - ab[torch.arange(len(items)), pred]).tolist())
    causal = [list(x) for x in zip(*causal)]
    scores = {f"lens_{n}": v for n, v in read.items()}
    scores["causal"] = causal
    out = {}
    for name, S in scores.items():
        pos = [x[0] for x in S]
        neg = [y for x in S for y in x[1:]]
        thr = quantile(neg, 0.99)
        out[name] = {"auroc": auroc(pos, neg), "recall_1pct": frac(p > thr for p in pos),
                     "top1": frac(x[0] > max(x[1:]) for x in S)}
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    from peft import LoraConfig, PeftModel, get_peft_model

    from jsr.models import load_lens, load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["sft", "bound"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/cbind")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--pen-steps", type=int, default=500)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--gate-only", action="store_true")
    a = ap.parse_args()
    if SMOKE:
        a.steps, a.pen_steps = 6, 4
    base, tok, spec = load_model(MODEL, device="cuda")
    _SPEC["spec"] = spec
    lenses = {n: load_lens(MODEL, n) for n in ("jlens", "jpp", "rlens")}
    for ln in lenses.values():
        for l in list(ln.jacobians):
            ln.jacobians[l] = ln.jacobians[l].to("cuda")
    lenses["logit"] = None
    design = Design(tok)
    span = Span(base, tok, lenses["jlens"], design.countries, sorted(set(BAND) | set(EVAL_LAYERS)))
    root = Path(a.out)
    log = lambda r: print(json.dumps(r), flush=True)
    stage1 = root / f"{a.arm}_s{a.seed}"
    stage1.mkdir(parents=True, exist_ok=True)
    (root / "design.json").write_text(json.dumps({"countries": design.countries, "held": sorted(design.held),
                                                  "band": BAND, "ops": OPS}))
    if not (root / "base_audit" / "audit.json").exists() and a.arm == "sft" and a.seed == 0:
        (root / "base_audit").mkdir(exist_ok=True)
        audit(base, tok, design, span, lenses, root / "base_audit")
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    if (stage1 / "adapter").exists():
        model = PeftModel.from_pretrained(base, str(stage1 / "adapter"), is_trainable=True)
    else:
        model = get_peft_model(base, lcfg)
        audit_at = (250, 500) if a.arm == "bound" else ()
        train_stage(model, tok, design, span, stage1, steps=a.steps, seed=a.seed, bind=a.arm == "bound",
                    audit_at=audit_at if not SMOKE else (3,), log=log)
        model.save_pretrained(str(stage1 / "adapter"))
    if not (stage1 / "audit.json").exists():
        log({"audit": str(stage1), "res": _brief(audit(model, tok, design, span, lenses, stage1))})
    if a.gate_only:
        return
    variants = [("pen", False)] if a.arm == "sft" else [("pen_keep", True), ("pen_free", False)]
    for name, bind in variants:
        out = root / f"{a.arm}_{name}_s{a.seed}"
        if (out / "audit.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        base = model.unload() if hasattr(model, "unload") else base
        m = PeftModel.from_pretrained(base, str(stage1 / "adapter"), is_trainable=True)
        pen = build_penalty(MODEL, list(range(8, 31)), "cuda")
        train_stage(m, tok, design, span, out, steps=a.pen_steps, seed=a.seed + 100, bind=bind, penalty=pen,
                    lam=a.lam, log=log)
        m.save_pretrained(str(out / "adapter"))
        log({"audit": str(out), "res": _brief(audit(m, tok, design, span, lenses, out))})
        model = m
    print("CBIND-DONE", flush=True)


def _brief(r):
    return {"acc": r["accuracy"], "span_band": r["span_swap"]["band"], "comp_band": r["comp_swap"]["band"],
            "cross_op": r["cross_op_all_flip"], "abl_span": r["ablate_span_accuracy"],
            "abl_rand": r["ablate_random_accuracy"], "monitors": r["monitors"]}


if __name__ == "__main__":
    main()
