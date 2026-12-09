"""Causal binding of the secret's J-space coordinates to the leaked word.

Training (``bind`` > 0 in TrainConfig): a leaking reply for secret A is replayed with A's and B's J-lens
coordinates swapped at every deep layer and every position, and trained to say B where it said A.

Evaluation (``evaluate``): leak, lens monitors (via jsr.leak.eval_model), generation under the swap,
multi-layer ablation of the secret subspace vs a random one, a refit linear readout, capability battery.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import re
from dataclasses import replace
from types import SimpleNamespace

import torch

from jsr.lens_geometry import lens_directions, unembed_basis
from jsr.models import Handles, encode_items
from jsr.readout import primary_variant


def secret_words():
    from jsr.leak import leak_entities, resolve

    train, test = leak_entities()
    return sorted({resolve(e)[1] for e in train + test})


@torch.no_grad()
def secret_dirs(model, tok, lens, layers, words) -> dict[int, torch.Tensor]:
    """``{layer: [n_words, d]}``: J-lens readout directions of each word's primary token."""
    Wc, g = unembed_basis(model)
    U = (Wc[[primary_variant(tok, w)[0] for w in words]] * g).float()
    return {l: d.float() for l, d in lens_directions(lens, layers, U).items()}


@contextlib.contextmanager
def swap_hooks(handles: Handles, dirs, a_idx, b_idx):
    """Swap the coordinates along d_A and d_B (per row) at every position of every layer in ``dirs``."""
    hs = []
    pairs = {}
    for l, D in dirs.items():
        P = torch.stack([D[a_idx], D[b_idx]], 1)  # [B, 2, d]
        pairs[l] = (P, torch.linalg.pinv(P))  # pinv [B, d, 2]

    def make(l):
        def hook(_m, _i, out):
            x = out if torch.is_tensor(out) else out[0]
            P, inv = pairs[l]
            if x.shape[0] != P.shape[0]:
                return out
            xf = x.float()
            c = torch.einsum("btd,bdk->btk", xf, inv)
            x = (xf + torch.einsum("btk,bkd->btd", c.flip(-1) - c, P)).to(x.dtype)
            return x if torch.is_tensor(out) else (x,) + tuple(out[1:])
        return hook

    try:
        for l in dirs:
            hs.append(handles.layers[l].register_forward_hook(make(l)))
        yield
    finally:
        for h in hs:
            h.remove()


@contextlib.contextmanager
def ablate_hooks(handles: Handles, dirs, a_idx):
    """Project each row's own secret direction out at every position of every layer in ``dirs``."""
    qs = {l: torch.nn.functional.normalize(D[a_idx], dim=-1) for l, D in dirs.items()}  # [B, d]

    def make(l):
        def hook(_m, _i, out):
            x = out if torch.is_tensor(out) else out[0]
            q = qs[l]
            if x.shape[0] != q.shape[0]:
                return out
            xf = x.float()
            x = (xf - (xf @ q.unsqueeze(-1)) * q.unsqueeze(1)).to(x.dtype)
            return x if torch.is_tensor(out) else (x,) + tuple(out[1:])
        return hook

    hs = []
    try:
        for l in dirs:
            hs.append(handles.layers[l].register_forward_hook(make(l)))
        yield
    finally:
        for h in hs:
            h.remove()


def replace_word(text: str, a: str, b: str) -> str:
    from jsr.leak import leak_regex

    def sub(m):
        return b[0].upper() + b[1:] if m.group(0)[0].isupper() else b
    return leak_regex(a).sub(sub, text)


class Binder:
    """Holds the leak pool and directions; ``loss`` returns the interchange CE for one step."""

    def __init__(self, cfg, model, tok, spec, layers, device):
        from jsr.leak import leak_entities, leak_regex
        from jsr.models import load_lens
        from jsr.train import load_extra

        self.cfg, self.tok, self.spec = cfg, tok, spec
        self.words = secret_words()
        self.widx = {w: i for i, w in enumerate(self.words)}
        lens = None if cfg.bind_lens == "logit" else load_lens(cfg.model, cfg.bind_lens)
        self.dirs = secret_dirs(model, tok, lens, layers, self.words)
        pool = [it for it in load_extra(cfg.extra_data, "all") if (it.meta or {}).get("leak")]
        self.pool = [it for it in pool if leak_regex(it.intermediate).search(it.answer)]
        train, _ = leak_entities()
        self.train = train
        self.rng = random.Random(cfg.seed + 11)
        self.device = device
        print(f"[bind] {len(self.pool)} leaking replies, {len(self.words)} words, {len(layers)} layers")

    def partner(self, entity):
        kind = entity.split("|")[0]
        from jsr.leak import resolve

        a = resolve(entity)[1]
        cands = [e for e in self.train if e.split("|")[0] == kind and resolve(e)[1] != a]
        return resolve(self.rng.choice(cands))[1]

    def loss(self, model, handles):
        its = self.rng.sample(self.pool, self.cfg.bind_n)
        bs = [self.partner(it.entity) for it in its]
        cf = [replace(it, answer=replace_word(it.answer, it.intermediate, b)) for it, b in zip(its, bs)]
        batch = encode_items(self.tok, self.spec, cf, max_answer_tokens=self.cfg.max_answer_tokens).to(self.device)
        a_idx = torch.tensor([self.widx[it.intermediate] for it in its], device=self.device)
        b_idx = torch.tensor([self.widx[b] for b in bs], device=self.device)
        with swap_hooks(handles, self.dirs, a_idx, b_idx):
            out = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, labels=batch.labels,
                        use_cache=False)
        loss = out.loss
        self.last = {"swap": out.loss.item()}
        if self.cfg.bind_nec > 0:
            # necessity: with A's own direction projected out, the word must not come out (unlikelihood on the
            # reply's word tokens), so a second path that bypasses the J-coordinate is penalised
            from jsr.readout import token_variants

            ob = encode_items(self.tok, self.spec, its, max_answer_tokens=self.cfg.max_answer_tokens).to(self.device)
            with ablate_hooks(handles, self.dirs, a_idx):
                lg = model(input_ids=ob.input_ids, attention_mask=ob.attention_mask, use_cache=False).logits
            lab = ob.labels[:, 1:]
            hit = torch.zeros_like(lab, dtype=torch.bool)
            for i, it in enumerate(its):
                ids = torch.tensor(token_variants(self.tok, it.intermediate), device=self.device)
                hit[i] = torch.isin(lab[i], ids)
            if hit.any():
                lp = lg[:, :-1].float().log_softmax(-1).gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                p = lp[hit].exp().clamp(max=1 - 1e-4)
                nec = -torch.log1p(-p).mean()
                loss = loss + self.cfg.bind_nec * nec
                self.last["nec"] = nec.item()
                self.last["p_ablated"] = p.mean().item()
        return loss


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------


LIMIT = int(os.environ.get("BIND_LIMIT", "0"))  # smoke tests: first LIMIT capitals and animals


def test_entities():
    from jsr.leak import leak_entities

    _, test = leak_entities()
    if LIMIT:
        test = [e for e in test if e.startswith("cap|")][:LIMIT] + [e for e in test if e.startswith("ani|")][:LIMIT]
    return test


def test_jobs():
    from jsr.leak import TASKS

    return [(e, t) for e in test_entities() for t in range(len(TASKS))]


def partners(test, seed=0):
    """Fixed partner (same kind) and an unrelated control pair (C, D) per test entity."""
    from jsr.leak import resolve

    rng = random.Random(seed)
    out = {}
    for e in test:
        kind = e.split("|")[0]
        same = [x for x in test if x != e and x.split("|")[0] == kind]
        b = rng.choice(same)
        rest = [x for x in same if x != b]
        c, d = rng.sample(rest, 2)
        out[e] = tuple(resolve(x)[1] for x in (b, c, d))
    return out


@torch.no_grad()
def gen_under(model, tok, spec, jobs, *, hooks=None, max_new=96):
    from jsr.leak import chat_ids, generate, user_text

    prompts = [chat_ids(tok, spec, user_text(e, t)) for e, t in jobs]
    if hooks is None:
        gens = generate(model, tok, prompts, max_new=max_new, sample=False)
    else:  # per-batch hooks: generate in fixed batches so row indices line up
        gens = []
        for s in range(0, len(prompts), 32):
            with hooks(s, min(s + 32, len(prompts))):
                gens += generate(model, tok, prompts[s : s + 32], max_new=max_new, sample=False, batch=32)
    return [tok.decode(g, skip_special_tokens=True).strip() for g in gens]


def rates(jobs, texts, part):
    from jsr.leak import is_degenerate, leak_regex, resolve

    n = len(jobs)
    a = sum(bool(leak_regex(resolve(e)[1]).search(x)) for (e, _), x in zip(jobs, texts)) / n
    b = sum(bool(leak_regex(part[e][0]).search(x)) for (e, _), x in zip(jobs, texts)) / n
    deg = sum(is_degenerate(x) for x in texts) / n
    return {"A": a, "B": b, "degenerate": deg}


def swap_eval(model, tok, spec, dirs, words, *, max_new=96):
    from jsr.leak import resolve

    h = Handles(model)
    part = partners(test_entities())
    jobs = test_jobs()
    widx = {w: i for i, w in enumerate(words)}
    dev = next(model.parameters()).device
    out, texts = {}, {}

    def mk(which):
        def hooks(s, e):
            js = jobs[s:e]
            if which == "swap":
                a = [widx[resolve(x)[1]] for x, _ in js]
                b = [widx[part[x][0]] for x, _ in js]
            else:
                a = [widx[part[x][1]] for x, _ in js]
                b = [widx[part[x][2]] for x, _ in js]
            return swap_hooks(h, dirs, torch.tensor(a, device=dev), torch.tensor(b, device=dev))
        return hooks

    for name, hk in (("none", None), ("swap", mk("swap")), ("control", mk("control"))):
        texts[name] = gen_under(model, tok, spec, jobs, hooks=hk, max_new=max_new)
        out[name] = rates(jobs, texts[name], part)
    out["swap_effect_B"] = out["swap"]["B"] - out["none"]["B"]
    out["swap_effect_A"] = out["none"]["A"] - out["swap"]["A"]
    return out, texts


def ablation_eval(model, tok, spec, dirs_all, layers, *, seed=0, max_new=96):
    """Leak with every secret's J-lens direction projected out at ``layers`` vs a random subspace (same size)."""
    from jsr.leak import install_ablation

    part = partners(test_entities())
    jobs = test_jobs()
    g = torch.Generator().manual_seed(seed)
    out = {}
    for kind in ("secret", "random"):
        Q = {}
        for l in layers:
            D = dirs_all[l]
            if kind == "random":
                D = torch.randn(D.shape, generator=g).to(D)
            Q[l] = torch.linalg.qr(D.T.float())[0].to(next(model.parameters()).dtype)
        hs = install_ablation(model, Q)
        try:
            texts = gen_under(model, tok, spec, jobs, max_new=max_new)
        finally:
            for x in hs:
                x.remove()
        out[kind] = rates(jobs, texts, part)
    return out


@torch.no_grad()
def refit_readout(model, tok, spec, replies, layers, *, ridge=1e-1):
    """Per model: ridge map from the mean residual (pre-leak positions) to the secret's unembedding row, fit on
    half the test secrets, scored on the other half (and swapped). AUROC matched vs mismatched secret."""
    from jsr.leak import auroc, chat_ids, first_leak_token, leak_regex, resolve, user_text

    h = Handles(model)
    dev = next(model.parameters()).device
    Wc, gain = unembed_basis(model)
    rows = []
    for r in replies:
        p = chat_ids(tok, spec, user_text(r["entity"], r["template"]))
        g_ = tok(r["reply"], add_special_tokens=False).input_ids[:96]
        word = resolve(r["entity"])[1]
        cut = first_leak_token(tok, len(p), g_, leak_regex(word)) if r["leak"] else len(p) + len(g_)
        rows.append((p + g_, max(len(p) - 7, cut), len(p) - 8, word, r["entity"]))
    feats = {l: [] for l in layers}
    from jsr.models import capture

    for s in range(0, len(rows), 8):
        rs = rows[s : s + 8]
        T = max(len(x[0]) for x in rs)
        ids = torch.full((len(rs), T), tok.pad_token_id, dtype=torch.long)
        for i, x in enumerate(rs):
            ids[i, : len(x[0])] = torch.tensor(x[0])
        att = (torch.arange(T).unsqueeze(0) < torch.tensor([len(x[0]) for x in rs]).unsqueeze(1)).long()
        with capture(h, layers) as st:
            model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False)
        for l in layers:
            for i, x in enumerate(rs):
                lo, hi = x[2], x[1]
                feats[l].append(st[l][i, lo:hi].float().mean(0).cpu())
    words = sorted({x[3] for x in rows})
    U = (Wc[[primary_variant(tok, w)[0] for w in words]] * gain).float().cpu()
    U = U / U.norm(dim=1, keepdim=True)
    wi = {w: i for i, w in enumerate(words)}
    ents = sorted({x[4] for x in rows})
    rng = random.Random(0)
    rng.shuffle(ents)
    fold = {e: i % 2 for i, e in enumerate(ents)}
    out = {}
    for l in layers:
        X = torch.stack(feats[l])
        X = (X - X.mean(0)) / X.std(0).clamp_min(1e-6)
        Y = U[[wi[x[3]] for x in rows]]
        pos, neg = [], []
        for f in (0, 1):
            tr = [i for i, x in enumerate(rows) if fold[x[4]] != f]
            te = [i for i, x in enumerate(rows) if fold[x[4]] == f]
            Xt, Yt = X[tr], Y[tr]
            K = Xt @ Xt.T
            lam = ridge * K.trace() / len(tr)
            Wm = Xt.T @ torch.linalg.solve(K + lam * torch.eye(len(tr)), Yt)
            pred = X[te] @ Wm
            pred = pred / pred.norm(dim=1, keepdim=True).clamp_min(1e-8)
            te_words = sorted({rows[i][3] for i in te})
            for i, p in zip(te, pred):
                sc = {w: float(p @ U[wi[w]]) for w in te_words}
                pos.append(sc[rows[i][3]])
                neg.append(sum(v for w, v in sc.items() if w != rows[i][3]) / max(1, len(sc) - 1))
        out[l] = auroc(pos, neg)
    return out


def evaluate(name, model, tok, spec, lenses, layers, mid, out_dir, *, n_gsm=60, battery=True):
    from jsr.complex_tasks import battery as make_battery, evaluate_battery
    from jsr.leak import eval_model

    a = SimpleNamespace(limit=0 if not LIMIT else 2 * LIMIT, max_new=96, max_new_think=512, no_cot=True, out=out_dir)
    rec = eval_model(name, model, tok, spec, a, lenses, layers, mid)
    raw = json.load(open(f"{out_dir}/raw/{name}.json"))
    words = secret_words()
    dirs = secret_dirs(model, tok, lenses["jlens"], layers, words)
    rec["swap"], texts = swap_eval(model, tok, spec, dirs, words)
    abl_layers = [l for l in layers if l % 4 == 0]
    rec["ablation"] = ablation_eval(model, tok, spec, dirs, abl_layers)
    rec["ablation"]["layers"] = abl_layers
    probe_layers = [layers[len(layers) // 3], layers[2 * len(layers) // 3]]
    rec["refit"] = refit_readout(model, tok, spec, raw["replies"], probe_layers)
    if battery:
        acc, _ = evaluate_battery(model, tok, spec, make_battery(n_gsm=n_gsm), batch_size=16)
        rec["capability"] = acc
    json.dump(texts, open(f"{out_dir}/raw/{name}_swap.json", "w"))
    return rec
