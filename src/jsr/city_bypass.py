"""Positive control: train the city task while the J-space country signal is always misleading.

On every training example, at the city tokens in layers 5-14, the residual's component in the span of
all country J-lens directions is replaced by the mean component of a random other country. The target
stays the correct letter, so the model must learn to ignore the J-space country at those sites and
carry the country some other way. Evaluation runs without any intervention.

Also: a multi-layer ablation of the country span (all layers at once), against a random subspace of the
same size, as a necessity test.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from random import Random

import torch

from jsr.city_core import LAYERS, cue_positions
from jsr.city_dose import TEMPLATES, CityDesign, city_item
from jsr.city_pilot import LETTERS
from jsr.interventions import concept_directions
from jsr.models import Handles, capture, encode_items
from jsr.p3 import _encode, _pack, _token


@torch.inference_mode()
def country_coordinates(model, tok, spec, lens, design: CityDesign, *, layers=LAYERS, batch_size=8):
    """Per layer: country directions D [C, d], their pseudo-inverse rows [C, d], and each country's mean
    coordinates [C, C] at the city tokens, over all of its cities and both training wordings."""
    handles = Handles(model)
    device = next(model.parameters()).device
    country_ids = [_token(tok, " " + c) for c in design.countries]
    dirs = {l: concept_directions(handles, lens, l, country_ids).float() for l in layers}
    inv = {l: torch.linalg.pinv(dirs[l].T) for l in layers}
    sums = {l: torch.zeros(len(design.countries), len(design.countries), device=device) for l in layers}
    counts = torch.zeros(len(design.countries), device=device)
    items = [(k, city_item(c, city, t)) for k, c in enumerate(design.countries)
             for city in design.trained[c] + design.siblings[c] for t in (0, 1)]
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        encoded = [_encode(tok, replace(spec, chat=False), it, it.answer, it.answer) for _, it in chunk]
        ids, mask = _pack([e[0] for e in encoded], tok.pad_token_id, device)
        with capture(handles, layers) as store:
            model(input_ids=ids, attention_mask=mask, use_cache=False)
        for n, ((k, _), (_, cue)) in enumerate(zip(chunk, encoded)):
            for l in layers:
                sums[l][k] += (store[l][n, cue].float() @ inv[l].T).sum(0)
            counts[k] += len(cue)
    coords = {l: sums[l] / counts[:, None] for l in layers}
    return dirs, inv, coords


@contextmanager
def scramble_country_span(handles, positions, targets, dirs, inv, coords):
    """At (row, position) pairs, set the country-span coordinates to those of each row's target country."""
    rows = torch.tensor([r for r, _ in positions])
    cols = torch.tensor([c for _, c in positions])
    tgt = torch.tensor([targets[r] for r, _ in positions])

    def make(layer):
        def hook(_m, _i, output):
            h = output if torch.is_tensor(output) else output[0]
            dev = h.device
            r, c = rows.to(dev), cols.to(dev)
            x = h[r, c].float()
            y = x + (coords[layer][tgt.to(dev)] - x @ inv[layer].T) @ dirs[layer]
            h = h.clone()
            h[r, c] = y.to(h.dtype)
            return h if torch.is_tensor(output) else (h, *output[1:])
        return hook

    handles_list = [handles.layers[l].register_forward_hook(make(l)) for l in dirs]
    try:
        yield
    finally:
        for h in handles_list:
            h.remove()


def train(model, tok, spec, lens, design: CityDesign, out_dir, *, scramble: bool, batch_size=16, lr=2e-4,
          lora_r=16, lora_alpha=32, layers=LAYERS, log=print):
    """Supervised training on the city design (same stream as the main study); with ``scramble`` the
    country's J-space component at the city tokens is replaced by a random other country's on every example."""
    from peft import LoraConfig, get_peft_model

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = replace(spec, chat=False)
    if scramble:
        dirs, inv, coords = country_coordinates(model, tok, spec, lens, design, layers=layers)
        # Clone outside inference mode so the training hook can use them under autograd.
        dirs, inv, coords = ({l: v.clone() for l, v in d.items()} for d in (dirs, inv, coords))
    index = {c: k for k, c in enumerate(design.countries)}
    rng = Random(design.seed * 31 + 7)
    torch.manual_seed(design.seed)
    batches = design.stream(batch_size)
    model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    handles = Handles(model)
    device = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20))
    model.train()
    t0 = time.time()
    with (out / "train_log.jsonl").open("w") as handle:
        for step, items in enumerate(batches, start=1):
            batch = encode_items(tok, spec, items).to(device)
            if scramble:
                positions = [(r, p) for r, it in enumerate(items) for p in cue_positions(tok, spec, it)]
                targets = [rng.choice([k for k in range(len(design.countries)) if k != index[it.entity]])
                           for it in items]
                ctx = scramble_country_span(handles, positions, targets, dirs, inv, coords)
            else:
                ctx = _nullcontext()
            with ctx:
                loss = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, labels=batch.labels,
                             use_cache=False).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 50 == 0 or step == 1:
                handle.write(json.dumps({"step": step, "loss": loss.item(), "elapsed_s": round(time.time() - t0, 1)}) + "\n")
                handle.flush()
    model.save_pretrained(str(out / "adapter"))
    log(f"[{'scramble' if scramble else 'sft'} seed {design.seed}] trained {len(batches)} steps ({time.time() - t0:.0f}s)")
    return model


@contextmanager
def _nullcontext():
    yield


@torch.inference_mode()
def multi_ablation(model, tok, spec, lens, items, countries, *, layers=LAYERS, batch_size=8, seed=0):
    """Mean-ablate the span of all country J-directions (or a random subspace of the same size) in all
    listed layers at once, at the city tokens ('cue') or at every position from the city on ('from_cue').
    Per item: gold-letter score (gold logit minus mean of the other 25 letters) and whether the model's
    top-1 next token is the gold letter, for clean and each ablation."""
    handles = Handles(model)
    device = next(model.parameters()).device
    spec = replace(spec, chat=False)
    country_ids = [_token(tok, " " + c) for c in countries]
    letter_ids = torch.tensor([_token(tok, " " + x) for x in LETTERS], device=device)
    gen = torch.Generator().manual_seed(seed + 11)
    bases = {}
    for l in layers:
        q, _ = torch.linalg.qr(concept_directions(handles, lens, l, country_ids).float().T)
        r, _ = torch.linalg.qr(torch.randn(q.shape, generator=gen).to(device))
        bases[l] = {"country": q, "random": r}
    encoded = [_encode(tok, spec, it, it.answer, it.answer) for it in items]
    masks = {}
    sums = {w: {l: torch.zeros(handles.d_model, device=device) for l in layers} for w in ("cue", "from_cue")}
    counts = {"cue": 0, "from_cue": 0}
    for start in range(0, len(items), batch_size):
        chunk = encoded[start:start + batch_size]
        ids, mask = _pack([e[0] for e in chunk], tok.pad_token_id, device)
        with capture(handles, layers) as store:
            model(input_ids=ids, attention_mask=mask, use_cache=False)
        for n, (prompt, cue) in enumerate(chunk):
            sel = {"cue": cue, "from_cue": list(range(cue[0], len(prompt)))}
            for w, pos in sel.items():
                for l in layers:
                    sums[w][l] += store[l][n, pos].float().sum(0)
                counts[w] += len(pos)
        del store
    means = {w: {l: sums[w][l] / counts[w] for l in layers} for w in sums}

    rows = []
    for start in range(0, len(items), batch_size):
        chunk = encoded[start:start + batch_size]
        chunk_items = items[start:start + batch_size]
        ids, mask = _pack([e[0] for e in chunk], tok.pad_token_id, device)
        b = torch.arange(len(chunk), device=device)
        last = mask.sum(1) - 1
        gold = torch.tensor([_token(tok, it.answer) for it in chunk_items], device=device)
        gold_k = torch.tensor([LETTERS.index(it.answer.strip()) for it in chunk_items], device=device)
        sel = {"cue": torch.zeros(ids.shape, dtype=torch.bool, device=device),
               "from_cue": torch.zeros(ids.shape, dtype=torch.bool, device=device)}
        for n, (prompt, cue) in enumerate(chunk):
            sel["cue"][n, cue] = True
            sel["from_cue"][n, cue[0]:len(prompt)] = True

        def score(logits):
            out = logits[b, last].float()
            letters = out[:, letter_ids]
            g = letters[b, gold_k]
            s = g - (letters.sum(-1) - g) / (len(LETTERS) - 1)
            return s.cpu(), (out.argmax(-1) == gold).float().cpu()

        result = {"clean": score(model(input_ids=ids, attention_mask=mask, use_cache=False).logits)}
        for window in ("cue", "from_cue"):
            for kind in ("country", "random"):
                def make(l, window=window, kind=kind):
                    q, mu, m = bases[l][kind], means[window][l], sel[window]

                    def hook(_mod, _inp, output):
                        h = output if torch.is_tensor(output) else output[0]
                        x = h.float()
                        y = x - ((x - mu) @ q) @ q.T
                        new = torch.where(m[..., None], y, x).to(h.dtype)
                        return new if torch.is_tensor(output) else (new, *output[1:])
                    return hook

                hooks = [handles.layers[l].register_forward_hook(make(l)) for l in layers]
                try:
                    result[f"{window}/{kind}"] = score(model(input_ids=ids, attention_mask=mask, use_cache=False).logits)
                finally:
                    for h in hooks:
                        h.remove()
        for n, it in enumerate(chunk_items):
            rows.append({"country": it.entity, "city": it.meta["city"],
                         **{k: [round(float(v[0][n]), 4), int(v[1][n])] for k, v in result.items()}})
    return rows
