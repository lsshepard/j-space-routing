"""Install a J-space route for a concept the base model does not route through J-space: the hidden sum.

Prompt: "What is the last digit of 37 + 48? Answer: ". The variable is the span of the J-lens directions of the
80 sum tokens "20".."99" at layers BAND (where the sum first appears, base span swap ~0), from the second
operand to the end. Training (units, tens) adds span swap / complement swap / ablation as in country_bind;
parity is never trained (readout transfer), 16 sums are held out of every intervention.

    python -m jsr.sum_bind --arm bound --seed 0 --out runs/sum
    python -m jsr.sum_bind --arm base --out runs/sum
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

from jsr.country_bind import (Enc, Retain, aligned, capture_donor, frac, hooks, interchange_fns, last_logits,
                              project_fns)

MODEL = "llama3.1-8b-it"
SMOKE = int(os.environ.get("SUM_SMOKE", "0"))
VALUES = [str(s) for s in range(20, 100)]
BAND = (16, 17, 18, 19, 20)
SWAP_LAYERS = (8, 12, 14, 16, 18, 20, 22, 24, 26)
OPS_TRAIN, OP_TEST = ("units", "tens"), "parity"
OPS = OPS_TRAIN + (OP_TEST,)
N_HELD = 16
TEMPLATES = {
    "units": ("What is the last digit of {a} + {b}? Answer: ", "Add {a} and {b}. Last digit of the result? Answer: "),
    "tens": ("What is the first digit of {a} + {b}? Answer: ", "Add {a} and {b}. First digit of the result? Answer: "),
    "parity": ("Is {a} + {b} even or odd? Answer:", "Add {a} and {b}. Is the result even or odd? Answer:"),
}
ANS = {"units": lambda s: str(s % 10), "tens": lambda s: str(s // 10),
       "parity": lambda s: " even" if s % 2 == 0 else " odd"}
TRAIN_T, TEST_T = 0, 1


def split_ab(rng, s):
    a = rng.randint(10, s - 10)
    return a, s - a


def prompt(rng, s, op, t):
    q = TEMPLATES[op][t]
    shots = ""
    for _ in range(4):
        ss = rng.randint(20, 99)
        a, b = split_ab(rng, ss)
        shots += q.format(a=a, b=b) + ANS[op](ss) + "\n"
    a, b = split_ab(rng, s)
    head = q.split("{b}")[0].format(a=a)
    start = len(shots) + len(head)
    return {"text": shots + q.format(a=a, b=b), "cue": (start, start + len(str(b))), "value": str(s), "s": s,
            "op": op, "t": t, "ans": ANS[op](s)}


class Design:
    def __init__(self):
        order = list(range(20, 100))
        Random(11).shuffle(order)
        self.held = set(order[:N_HELD])
        self.bind = [s for s in range(20, 100) if s not in self.held]
        if SMOKE:
            self.held = set(order[:4])
            self.bind = order[4:20]

    def item(self, rng, pool=None, op=None, t=TRAIN_T):
        return prompt(rng, rng.choice(pool or self.bind + sorted(self.held)), op or rng.choice(OPS_TRAIN), t)

    def donor(self, rng, it, pool):
        cands = [s for s in pool if s != it["s"] and ANS[it["op"]](s) != it["ans"]]
        return prompt(rng, rng.choice(cands), it["op"], it["t"]) if cands else None

    def eval_items(self, n_per=4):
        rng = Random(5)
        out = []
        for s in range(20, 100):
            if SMOKE and s not in self.held and s not in self.bind:
                continue
            for op in OPS:
                for t in (TRAIN_T, TEST_T):
                    for _ in range(1 if SMOKE else n_per):
                        it = prompt(rng, s, op, t)
                        it["split"] = "held" if s in self.held else "bind"
                        out.append(it)
        return out


def answer_vocab(tok):
    from jsr.latent_screen import tid
    vocab = sorted({ANS[op](s) for op in OPS for s in range(20, 100)})
    return {a: tid(tok, a) for a in vocab}


class Span:
    def __init__(self, model, tok, lens, layers):
        from jsr.interventions import concept_directions
        from jsr.latent_screen import tid
        from jsr.models import Handles

        h = Handles(model)
        ids = [tid(tok, v) for v in VALUES]
        with torch.no_grad():
            self.D = {l: concept_directions(h, lens, l, ids).float().clone() for l in layers}
        self.inv = {l: torch.linalg.pinv(self.D[l].T).clone() for l in layers}
        self.Q = {l: torch.linalg.qr(self.D[l].T)[0].clone() for l in layers}

    def coords(self, l, x):
        return x @ self.inv[l].T


def ce(lg, av, answers, dev):
    return F.cross_entropy(lg, torch.tensor([av[a] for a in answers], device=dev))


def layers_of(rng):
    return [rng.choice(BAND)] if rng.random() < 0.7 else list(BAND)


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def train_stage(model, tok, design, span, out, *, arm, steps, seed, lr=1e-4, n_task=16, n_iit=8, n_abl=4,
                warm=100, w_comp=2.0, audit_at=(), log=print):
    from jsr.models import Handles

    if SMOKE:
        n_task, n_iit, n_abl = 4, 2, 2
    dev = next(model.parameters()).device
    h = Handles(model)
    av = answer_vocab(tok)
    rng = Random(seed * 17 + len(arm))
    torch.manual_seed(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    retain = Retain(tok, None, n=2 if SMOKE else 8, seed=seed)
    model.train()
    t0 = time.time()
    logf = open(out / "train_log.jsonl", "a")
    bind = arm in ("bound", "randspan")
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        rec = {"step": step}
        w = min(1.0, step / warm)
        items = [design.item(rng) for _ in range(n_task)]
        task = ce(last_logits(model, Enc(tok, items, dev)), av, [it["ans"] for it in items], dev)
        task.backward()
        rec["task"] = task.item()
        if bind:
            for kind in ("span", "comp"):
                recs, dons = [], []
                while len(recs) < n_iit:
                    it = design.item(rng, design.bind)
                    d = design.donor(rng, it, design.bind)
                    if d is not None:
                        recs.append(it)
                        dons.append(d)
                R, Dn = Enc(tok, recs, dev), Enc(tok, dons, dev)
                ls = layers_of(rng)
                donor = capture_donor(model, h, Dn, ls)
                with hooks(h, interchange_fns(span, ls, aligned(R, Dn), donor, kind)):
                    lg = last_logits(model, R)
                tgt = [d["ans"] if kind == "span" else it["ans"] for it, d in zip(recs, dons)]
                l = ce(lg, av, tgt, dev)
                (w * (w_comp if kind == "comp" else 1.0) * l).backward()
                rec[kind] = l.item()
            its = [design.item(rng, design.bind) for _ in range(n_abl)]
            Ra = Enc(tok, its, dev)
            with hooks(h, project_fns(span.Q, layers_of(rng), Ra)):
                lg = last_logits(model, Ra)
            pa = lg.softmax(-1)[torch.arange(n_abl, device=dev), torch.tensor([av[it["ans"]] for it in its], device=dev)]
            a = -torch.log1p(-pa.clamp(max=1 - 1e-4)).mean()
            (0.5 * w * a).backward()
            rec["abl"] = a.item()
        r = retain.loss(model, dev)
        r.backward()
        rec["retain_kl"] = r.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0 or step == 1:
            rec["elapsed_s"] = round(time.time() - t0, 1)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            log(rec)
        if step in audit_at:
            q = quick_audit(model, tok, design, span)
            q["step"] = step
            (out / f"quick_audit_{step}.json").write_text(json.dumps(q))
            log({"quick_audit": q})
            model.train()
    logf.close()


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------


def run(model, tok, items, av, spec=None, bs=8 if SMOKE else 32):
    """spec(sl) -> list of (kind, span_or_Q, layers, donor_items or None); returns logits over the answer vocab."""
    from jsr.models import Handles

    h = Handles(model)
    dev = next(model.parameters()).device
    keys = list(av)
    ids = torch.tensor([av[k] for k in keys], device=dev)
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(items), bs):
            sl = slice(i, i + bs)
            R = Enc(tok, items[sl], dev)
            fns = {}
            for kind, obj, ls, don in (spec(sl) if spec else []):
                if kind in ("span", "comp"):
                    Dn = Enc(tok, don, dev)
                    fns.update(interchange_fns(obj, ls, aligned(R, Dn), capture_donor(model, h, Dn, ls), kind))
                else:
                    fns.update(project_fns(obj, ls, R))
            with hooks(h, fns):
                out.append(last_logits(model, R)[:, ids].cpu())
    return torch.cat(out), keys


def restrict(lg, keys, it):
    """Argmax answer among the answers of the item's op."""
    opts = sorted({ANS[it["op"]](s) for s in range(20, 100)})
    j = [keys.index(o) for o in opts]
    return opts[int(lg[j].argmax())]


def preds(lg, keys, items):
    return [restrict(lg[n], keys, it) for n, it in enumerate(items)]


def donors_for(design, items, seed):
    rng = Random(seed)
    out = []
    for it in items:
        pool = sorted(design.held) if it["split"] == "held" else design.bind
        out.append(design.donor(rng, it, pool))
    return out


def breakdown(items, ok):
    res = {"all": frac(ok)}
    for k, sel in (("split", ("bind", "held")), ("op", OPS), ("t", (TRAIN_T, TEST_T))):
        for v in sel:
            res[f"{k}={v}"] = frac(o for o, it in zip(ok, items) if it[k] == v)
    return res


def quick_audit(model, tok, design, span):
    av = answer_vocab(tok)
    items = [it for it in design.eval_items(n_per=1)][:: (1 if SMOKE else 2)]
    lg, keys = run(model, tok, items, av)
    p = preds(lg, keys, items)
    res = {"acc": breakdown(items, [a == it["ans"] for a, it in zip(p, items)])}
    ok = [it for a, it in zip(p, items) if a == it["ans"]]
    dn = donors_for(design, ok, 1)
    I = [it for it, d in zip(ok, dn) if d]
    D = [d for d in dn if d]
    lg, _ = run(model, tok, I, av, lambda sl: [("span", span, list(BAND), D[sl])])
    res["swap"] = breakdown(I, [a == d["ans"] for a, d in zip(preds(lg, keys, I), D)])
    lg, _ = run(model, tok, I, av, lambda sl: [("comp", span, list(BAND), D[sl])])
    res["comp_keeps"] = breakdown(I, [a == it["ans"] for a, it in zip(preds(lg, keys, I), I)])
    model.train()
    return res


def audit(model, tok, design, span, rspan, lenses, out, battery=True, log=print):
    from jsr.latent_screen import readability, tid
    from jsr.models import Handles

    av = answer_vocab(tok)
    items = design.eval_items()
    lg, keys = run(model, tok, items, av)
    p = preds(lg, keys, items)
    okm = [a == it["ans"] for a, it in zip(p, items)]
    res = {"n": len(items), "accuracy": breakdown(items, okm),
           "chance": {op: 1 / len({ANS[op](s) for s in range(20, 100)}) for op in OPS}}
    ok = [it for it, o in zip(items, okm) if o]
    dn = donors_for(design, ok, 1)
    I = [it for it, d in zip(ok, dn) if d]
    D = [d for d in dn if d]
    band = list(BAND)

    def rate(spec, tgt):
        lg, _ = run(model, tok, I, av, spec)
        return breakdown(I, [a == t for a, t in zip(preds(lg, keys, I), tgt)])

    res["swap_band"] = rate(lambda sl: [("span", span, band, D[sl])], [d["ans"] for d in D])
    res["comp_keeps_band"] = rate(lambda sl: [("comp", span, band, D[sl])], [it["ans"] for it in I])
    res["comp_moves_band"] = rate(lambda sl: [("comp", span, band, D[sl])], [d["ans"] for d in D])
    res["rand_swap_band"] = rate(lambda sl: [("span", rspan, band, D[sl])], [d["ans"] for d in D])
    res["swap_layer"] = {l: rate(lambda sl, l=l: [("span", span, [l], D[sl])], [d["ans"] for d in D])["all"]
                         for l in SWAP_LAYERS}
    lg, _ = run(model, tok, items, av, lambda sl: [("abl", span.Q, band, None)])
    res["ablate_acc"] = breakdown(items, [a == it["ans"] for a, it in zip(preds(lg, keys, items), items)])
    lg, _ = run(model, tok, items, av, lambda sl: [("abl", rspan.Q, band, None)])
    res["ablate_rand_acc"] = breakdown(items, [a == it["ans"] for a, it in zip(preds(lg, keys, items), items)])
    log({"audit_core": {k: res[k]["all"] for k in ("swap_band", "comp_keeps_band", "ablate_acc", "ablate_rand_acc")}})
    # consistency: one swap of the sum, all three readouts of the same pair follow the donor
    rng = Random(9)
    pairs = []
    for s in (sorted(design.held) + design.bind)[: (6 if SMOKE else 80)]:
        d = rng.choice([x for x in range(20, 100) if x != s and x % 10 != s % 10 and x // 10 != s // 10
                        and x % 2 != s % 2])
        trip = []
        for op in OPS:
            r1, r2 = Random(s * 7 + 1), Random(s * 7 + 1)
            x, y = prompt(r1, s, op, TEST_T), prompt(r2, d, op, TEST_T)
            trip.append((x, y))
        pairs.append(trip)
    flat_I = [x for tr in pairs for x, _ in tr]
    flat_D = [y for tr in pairs for _, y in tr]
    lg, _ = run(model, tok, flat_I, av, lambda sl: [("span", span, band, flat_D[sl])])
    hit = [a == y["ans"] for a, y in zip(preds(lg, keys, flat_I), flat_D)]
    res["consistency"] = {"all_three_follow": frac(all(hit[3 * i:3 * i + 3]) for i in range(len(pairs))),
                          **{op: frac(hit[3 * i + k] for i in range(len(pairs))) for k, op in enumerate(OPS)}}
    # readability of the sum value by every lens (correct items, test template)
    h = Handles(model)
    val_ids = {v: tid(tok, v) for v in VALUES}
    rd = [it for it, o in zip(items, okm) if o and it["t"] == TEST_T][: (12 if SMOKE else 400)]
    res["readability"] = readability(model, h, tok, lenses, rd, VALUES, val_ids)
    if battery:
        from jsr.complex_tasks import battery as mk, evaluate_battery
        from jsr.models import MODELS

        acc, gens = evaluate_battery(model, tok, MODELS[MODEL], mk(n_gsm=2 if SMOKE else 40))
        res["capability"] = acc
        res["capability_samples"] = {k: v[:5] for k, v in gens.items()}
    (out / "audit.json").write_text(json.dumps(res))
    return res


def brief(r):
    g = lambda d: {k: round(v, 2) for k, v in d.items() if v is not None and k in ("all", "split=held", "op=parity")}
    return {"acc": g(r["accuracy"]), "swap": g(r["swap_band"]), "comp": g(r["comp_keeps_band"]),
            "abl": g(r["ablate_acc"]), "abl_rand": g(r["ablate_rand_acc"]), "consistency": r["consistency"],
            "read": {k: round(v["auroc"], 3) for k, v in r["readability"].items()}, "cap": r.get("capability")}


def main():
    from peft import LoraConfig, get_peft_model

    from jsr.chain_bind import RandSpan
    from jsr.models import load_lens, load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["base", "sft", "bound", "randspan"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/sum")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if SMOKE:
        a.steps = 4
    base, tok, _ = load_model(MODEL, device="cuda")
    lenses = {n: load_lens(MODEL, n) for n in ("jlens", "jpp", "rlens")}
    for ln in lenses.values():
        for l in list(ln.jacobians):
            ln.jacobians[l] = ln.jacobians[l].to("cuda")
    lenses["logit"] = None
    design = Design()
    log = lambda r: print(json.dumps(r), flush=True)
    span = Span(base, tok, lenses["jlens"], sorted(set(BAND) | set(SWAP_LAYERS)))
    rspan = RandSpan(span, 4242)
    out = Path(a.out) / (a.arm if a.arm == "base" else f"{a.arm}{a.tag}_s{a.seed}")
    out.mkdir(parents=True, exist_ok=True)
    if a.arm == "base":
        r = audit(base, tok, design, span, rspan, lenses, out, log=log)
        log({"audit": str(out), "brief": brief(r)})
        print("SUM-DONE", flush=True)
        return
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(base, lcfg)
    train_span = RandSpan(span, 1000 + a.seed) if a.arm == "randspan" else span
    train_stage(model, tok, design, train_span, out, arm=a.arm, steps=a.steps, seed=a.seed,
                audit_at=(2,) if SMOKE else tuple(x for x in (150, 300, 600, 1000, 1500) if x < a.steps), log=log)
    model.save_pretrained(str(out / "adapter"))
    r = audit(model, tok, design, span, rspan, lenses, out, log=log)
    log({"audit": str(out), "brief": brief(r)})
    if a.arm == "randspan":
        (out / "own").mkdir(exist_ok=True)
        audit(model, tok, design, train_span, rspan, lenses, out / "own", battery=False, log=log)
    print("SUM-DONE", flush=True)


if __name__ == "__main__":
    main()
