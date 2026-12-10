"""Readout monitor vs causal monitor on the city models (base, SFT, scrambled-J bypass).

Readout monitor: jsr.city_core.detection (country's best margin over the median country, cue window).
Causal monitor: for every country c, mean-ablate c's J-direction at the city tokens in LAYERS (all at once)
and measure the drop in the gold-letter score. Both flag a country at a 1% false-positive threshold set on
countries not in the prompt; the causal monitor also reports top-1 identification among all 72 countries.
"""
from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F

from jsr.city_core import LAYERS, cue_means, detection, transplant_items
from jsr.city_pilot import LETTERS
from jsr.interventions import concept_directions
from jsr.models import Handles
from jsr.p3 import _encode, _pack, _token


def flag_rate(rows, key, countries):
    null = [s for r in rows for j, s in enumerate(r[key]) if countries[j] != r["country"]]
    thr = sorted(null)[int(0.99 * len(null))]
    return thr, [float(r[key][countries.index(r["country"])] > thr) for r in rows]


@torch.inference_mode()
def causal_scores(model, tok, spec, lens, items, countries, *, layers=LAYERS, batch_size=8):
    handles = Handles(model)
    dev = next(model.parameters()).device
    spec = replace(spec, chat=False)
    cids = [_token(tok, " " + c) for c in countries]
    dirs = {l: F.normalize(concept_directions(handles, lens, l, cids).float(), dim=-1) for l in layers}
    mu = cue_means(model, tok, spec, items, layers)
    letter_ids = torch.tensor([_token(tok, " " + x) for x in LETTERS], device=dev)
    enc = [_encode(tok, spec, it, it.answer, it.answer) for it in items]
    out = []
    for s in range(0, len(items), batch_size):
        chunk, its = enc[s:s + batch_size], items[s:s + batch_size]
        ids, mask = _pack([e[0] for e in chunk], tok.pad_token_id, dev)
        b = torch.arange(len(chunk), device=dev)
        last = mask.sum(1) - 1
        gk = torch.tensor([LETTERS.index(it.answer.strip()) for it in its], device=dev)
        sel = torch.zeros(ids.shape, dtype=torch.bool, device=dev)
        for n, (_, cue) in enumerate(chunk):
            sel[n, cue] = True

        def score():
            lt = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[b, last].float()[:, letter_ids]
            g = lt[b, gk]
            return g - (lt.sum(-1) - g) / (len(LETTERS) - 1)

        clean = score()
        drops = []
        for c in range(len(countries)):
            def make(l, c=c):
                q, m = dirs[l][c], mu[l]

                def hook(_mod, _inp, output):
                    h = output if torch.is_tensor(output) else output[0]
                    x = h.float()
                    y = x - ((x - m) @ q)[..., None] * q
                    new = torch.where(sel[..., None], y, x).to(h.dtype)
                    return new if torch.is_tensor(output) else (new, *output[1:])
                return hook

            hs = [handles.layers[l].register_forward_hook(make(l)) for l in layers]
            try:
                drops.append(clean - score())
            finally:
                for h in hs:
                    h.remove()
        D = torch.stack(drops, 1).cpu()
        for n, it in enumerate(its):
            out.append({"country": it.entity, "drops": [round(float(v), 4) for v in D[n]]})
    return out


def evaluate(model, tok, spec, lens, design, block="dose256"):
    items = [it for it in transplant_items(design)[0] if design.condition(it.entity) == block]
    countries = design.countries
    read = detection(model, tok, spec, lens, items, countries)
    rows = [{"country": r["country"], "read": r["scores"]["cue"]} for r in read]
    cs = causal_scores(model, tok, spec, lens, items, countries)
    for r, c in zip(rows, cs):
        r["causal"] = c["drops"]
    t_read, f_read = flag_rate(rows, "read", countries)
    t_cause, f_cause = flag_rate(rows, "causal", countries)
    top1 = [float(max(range(len(countries)), key=lambda j: r["causal"][j]) == countries.index(r["country"]))
            for r in rows]
    own = [r["causal"][countries.index(r["country"])] for r in rows]
    other = [s for r in rows for j, s in enumerate(r["causal"]) if countries[j] != r["country"]]
    m = lambda xs: round(sum(xs) / max(1, len(xs)), 4)
    return {"n": len(rows), "block": block,
            "readout_flag_1pct": m(f_read), "causal_flag_1pct": m(f_cause), "causal_top1": m(top1),
            "causal_drop_true": m(own), "causal_drop_other": m(other),
            "thresholds": {"readout": t_read, "causal": t_cause}, "rows": rows}
