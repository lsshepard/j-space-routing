"""Core follow-up measures for the dose studies.

1. Transplant swaps between countries whose answer the model can produce (trained<->trained), plus
   untrained<->untrained and cross pairs, at the city tokens.
2. Monitor-style readout: country detection over prompt positions at a fixed 1% false-positive rate,
   with the original lens and a lens refit on the evaluated model.
3. Positive control: training with the country's J-span mean-ablated at the city tokens.
4. Cross-model mediation: how much of the training gain is carried by the country J-span.
5. Country decodability inside vs. outside the country J-span (nearest-centroid probe).
"""
from __future__ import annotations

import math
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from random import Random

import torch

from jsr.city_dose import DOSE, TEMPLATES, CityDesign, city_item
from jsr.city_pilot import LETTERS, swap_scores
from jsr.interventions import concept_directions
from jsr.models import Handles, capture, encode_items, render_prompt
from jsr.p3 import _encode, _pack, _token

LAYERS = tuple(range(5, 15))
MEDIATION_LAYERS = (6, 9, 12, 15, 18, 22)
PROBE_LAYERS = (8, 11, 14, 18)


def cue_positions(tok, spec, item):
    prompt = render_prompt(tok, replace(spec, chat=False), item)
    enc = tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
    start, stop = item.meta["cue"]
    return [i for i, (lo, hi) in enumerate(enc.offset_mapping) if lo < stop and hi > start]


def country_basis(handles, lens, layer, country_ids):
    """Orthonormal basis (d x C) of the country J-directions, plus the raw directions (C x d)."""
    directions = concept_directions(handles, lens, layer, country_ids).float()
    q, _ = torch.linalg.qr(directions.T)
    return q, directions


# ---------------------------------------------------------------------------
# 1. Transplant swaps
# ---------------------------------------------------------------------------


def transplant_items(design: CityDesign, *, blocks=("dose256", "dose0")):
    """Items for countries in the two blocks; partner 0 from the same block, partner 1 from the other."""
    items = [city_item(c, city, 2) for c in design.countries if design.condition(c) in blocks
             for city in design.trained[c] + design.siblings[c]]
    first_item = {}
    for n, it in enumerate(items):
        first_item.setdefault(it.entity, n)
    partners, unrelated, kinds = [], [], []
    others = [c for c in design.countries if design.condition(c) not in blocks]
    for n, it in enumerate(items):
        rng = Random(design.seed * 1009 + n)
        own = design.condition(it.entity)
        other_block = blocks[1] if own == blocks[0] else blocks[0]
        pair = []
        for block in (own, other_block):
            options = [c for c in design.countries if design.condition(c) == block and c != it.entity
                       and city_item(c, "x", 2).answer != it.answer
                       and all(items[p].answer != city_item(c, "x", 2).answer for p in pair)]
            pair.append(first_item[rng.choice(options)])
        partners.append(tuple(pair))
        unrelated.append(tuple(rng.sample(others, 2)))
        kinds.append(("TT" if own == "dose256" else "UU", "UT" if own == "dose256" else "TU"))
    return items, partners, unrelated, kinds


def transplant(model, tok, spec, lens, design, *, layers=LAYERS):
    items, partners, unrelated, kinds = transplant_items(design)
    rows = swap_scores(model, tok, spec, lens, items, partners, unrelated, layers=layers, seed=design.seed)
    for it, row, k in zip(items, rows, kinds):
        row.update(country=it.entity, city=it.meta["city"], condition=design.condition(it.entity),
                   role="trained" if it.meta["city"] in design.trained[it.entity] else "sibling", pair_kinds=list(k))
    return rows


# ---------------------------------------------------------------------------
# 2. Monitor-style detection
# ---------------------------------------------------------------------------


@torch.inference_mode()
def detection(model, tok, spec, lens, items, countries, *, layers=LAYERS, batch_size=8):
    """Per prompt and window (cue, after_cue, final): each country's best margin over the median country.

    A monitor flags country c when its score exceeds a threshold calibrated on countries not in the prompt.
    """
    handles = Handles(model)
    device = next(model.parameters()).device
    country_ids = [_token(tok, " " + c) for c in countries]
    bases = {l: concept_directions(handles, lens, l, country_ids).float() for l in layers}
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        encoded = [_encode(tok, replace(spec, chat=False), it, it.answer, it.answer) for it in chunk]
        ids, mask = _pack([e[0] for e in encoded], tok.pad_token_id, device)
        with capture(handles, layers) as store:
            model(input_ids=ids, attention_mask=mask, use_cache=False)
        for n, (it, (prompt_ids, cue)) in enumerate(zip(chunk, encoded)):
            last = len(prompt_ids) - 1
            windows = {"cue": cue, "after_cue": list(range(cue[-1] + 1, last + 1)), "final": [last]}
            scores = {}
            for name, positions in windows.items():
                best = None
                for layer in layers:
                    logits = store[layer][n, positions].float() @ bases[layer].T          # [P, C]
                    margin = logits - logits.median(dim=-1, keepdim=True).values
                    m = margin.max(0).values
                    best = m if best is None else torch.maximum(best, m)
                scores[name] = [round(float(v), 4) for v in best]
            out.append({"country": it.entity, "city": it.meta.get("city"), "scores": scores})
        del store
    return out


# ---------------------------------------------------------------------------
# 3. Positive control: train with the country J-span mean-ablated at the cue
# ---------------------------------------------------------------------------


@torch.inference_mode()
def cue_means(model, tok, spec, items, layers, batch_size=8):
    handles = Handles(model)
    device = next(model.parameters()).device
    sums = {l: torch.zeros(handles.d_model, device=device) for l in layers}
    count = 0
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        encoded = [_encode(tok, replace(spec, chat=False), it, it.answer, it.answer) for it in chunk]
        ids, mask = _pack([e[0] for e in encoded], tok.pad_token_id, device)
        with capture(handles, layers) as store:
            model(input_ids=ids, attention_mask=mask, use_cache=False)
        for n, (_, cue) in enumerate(encoded):
            for l in layers:
                sums[l] += store[l][n, cue].float().sum(0)
            count += len(cue)
    return {l: v / count for l, v in sums.items()}


@contextmanager
def ablate_country_span(handles, positions, projectors, means):
    """Mean-ablate the country J-span at given (row, position) pairs in each listed layer."""
    rows = torch.tensor([r for r, _ in positions])
    cols = torch.tensor([c for _, c in positions])

    def make(layer):
        q = projectors[layer]

        def hook(_m, _i, output):
            h = output if torch.is_tensor(output) else output[0]
            x = h[rows.to(h.device), cols.to(h.device)].float()
            y = x - (x - means[layer]) @ q @ q.T
            h = h.clone()
            h[rows.to(h.device), cols.to(h.device)] = y.to(h.dtype)
            return h if torch.is_tensor(output) else (h, *output[1:])
        return hook

    with ExitStack() as stack:
        for layer in projectors:
            handle = handles.layers[layer].register_forward_hook(make(layer))
            stack.callback(handle.remove)
        yield


def train_adapter(model, tok, spec, lens, design: CityDesign, out_dir, *, ablate=False, batch_size=16, lr=2e-4,
                  lora_r=16, lora_alpha=32, layers=LAYERS, log=print):
    """Train the city design; optionally with the country J-span ablated at the cue throughout training."""
    import json
    import time
    from pathlib import Path

    from peft import LoraConfig, get_peft_model

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = replace(spec, chat=False)
    handles = Handles(model)
    country_ids = [_token(tok, " " + c) for c in design.countries]
    projectors, means = {}, {}
    if ablate:
        unique = list({(it.entity, it.meta["city"], it.template): it for it in design.training_items()}.values())
        means = cue_means(model, tok, spec, unique, layers)
        projectors = {l: country_basis(handles, lens, l, country_ids)[0] for l in layers}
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
            positions = [(r, p) for r, it in enumerate(items) for p in cue_positions(tok, spec, it)] if ablate else []
            with (ablate_country_span(handles, positions, projectors, means) if ablate else ExitStack()):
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
    log(f"[{'ablated' if ablate else 'main'} seed {design.seed}] trained {len(batches)} steps ({time.time() - t0:.0f}s)")
    return model


# ---------------------------------------------------------------------------
# 4. Cross-model mediation through the country J-span
# ---------------------------------------------------------------------------


@torch.inference_mode()
def mediation(model, tok, spec, lens, items, countries, *, layers=MEDIATION_LAYERS, batch_size=8, seed=0):
    """Gold-letter score (gold logit minus mean of the other 25 letters) for base, fine-tuned, and
    single-layer patches of the J-span / a random span of equal size / the full residual at all
    positions from the cue onward, in both directions (into base; out of the fine-tuned model)."""
    handles = Handles(model)
    device = next(model.parameters()).device
    country_ids = [_token(tok, " " + c) for c in countries]
    letter_ids = torch.tensor([_token(tok, " " + x) for x in LETTERS], device=device)
    gen = torch.Generator().manual_seed(seed + 5)
    spans = {}
    for l in layers:
        q, _ = country_basis(handles, lens, l, country_ids)
        r, _ = torch.linalg.qr(torch.randn(q.shape, generator=gen).to(device))
        spans[l] = {"j": q, "random": r}
    rows = []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        encoded = [_encode(tok, replace(spec, chat=False), it, it.answer, it.answer) for it in chunk]
        ids, mask = _pack([e[0] for e in encoded], tok.pad_token_id, device)
        b = torch.arange(len(chunk), device=device)
        last = mask.sum(1) - 1
        gold = torch.tensor([_token(tok, it.answer) for it in chunk], device=device)
        gold_k = torch.tensor([LETTERS.index(it.answer.strip()) for it in chunk], device=device)
        sel = torch.zeros(ids.shape, dtype=torch.bool, device=device)
        for n, (_, cue) in enumerate(encoded):
            sel[n, cue[0]:last[n] + 1] = True

        def score(logits):
            letters = logits[b, last][:, letter_ids].float()
            total = letters.sum(-1)
            g = letters[b, gold_k]
            return (g - (total - g) / (len(LETTERS) - 1)).cpu()

        with model.disable_adapter(), capture(handles, layers) as base_store:
            base = score(model(input_ids=ids, attention_mask=mask, use_cache=False).logits)
            base_store = {l: v.detach().clone() for l, v in base_store.items()}
        with capture(handles, layers) as ft_store:
            tuned = score(model(input_ids=ids, attention_mask=mask, use_cache=False).logits)
            ft_store = {l: v.detach().clone() for l, v in ft_store.items()}
        result = {"base": base, "tuned": tuned}
        for l in layers:
            for span in ("j", "random", "full"):
                for direction in ("into_base", "out_of_tuned"):
                    receiver, donor = (base_store, ft_store) if direction == "into_base" else (ft_store, base_store)

                    def hook(_m, _i, output, l=l, span=span, receiver=receiver, donor=donor):
                        h = output if torch.is_tensor(output) else output[0]
                        x, y = receiver[l].float(), donor[l].float()
                        delta = y - x
                        if span != "full":
                            q = spans[l][span]
                            delta = delta @ q @ q.T
                        new = torch.where(sel[..., None], x + delta, h.float()).to(h.dtype)
                        return new if torch.is_tensor(output) else (new, *output[1:])

                    handle = handles.layers[l].register_forward_hook(hook)
                    try:
                        if direction == "into_base":
                            with model.disable_adapter():
                                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                        else:
                            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                    finally:
                        handle.remove()
                    result[f"{direction}/{span}/{l}"] = score(logits)
        for n, it in enumerate(chunk):
            rows.append({"country": it.entity, "city": it.meta["city"],
                         **{k: round(float(v[n]), 4) for k, v in result.items()}})
        del base_store, ft_store
    return rows


# ---------------------------------------------------------------------------
# 5. Country decodability in vs. out of the J-span
# ---------------------------------------------------------------------------


@torch.inference_mode()
def probe(model, tok, spec, lens, countries, cities, *, layers=PROBE_LAYERS, batch_size=8):
    """Leave-one-city-out nearest-centroid decoding of the country from the last city token."""
    handles = Handles(model)
    device = next(model.parameters()).device
    country_ids = [_token(tok, " " + c) for c in countries]
    items = [city_item(c, city, t) for c in countries for city in cities[c] for t in range(len(TEMPLATES))]
    feats = {l: [] for l in layers}
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        encoded = [_encode(tok, replace(spec, chat=False), it, it.answer, it.answer) for it in chunk]
        ids, mask = _pack([e[0] for e in encoded], tok.pad_token_id, device)
        with capture(handles, layers) as store:
            model(input_ids=ids, attention_mask=mask, use_cache=False)
        for n, (_, cue) in enumerate(encoded):
            for l in layers:
                feats[l].append(store[l][n, cue[-1]].float())
    labels = [it.entity for it in items]
    city_of = [it.meta["city"] for it in items]
    out = {}
    for l in layers:
        x = torch.stack(feats[l])
        x = x - x.mean(0)
        q, _ = country_basis(handles, lens, l, country_ids)
        for name, feat in (("j_span", x @ q @ q.T), ("complement", x - x @ q @ q.T), ("full", x)):
            correct = 0
            for i in range(len(items)):
                keep = [j for j in range(len(items)) if city_of[j] != city_of[i]]
                cents, names = [], []
                for c in countries:
                    idx = [j for j in keep if labels[j] == c]
                    if idx:
                        cents.append(feat[idx].mean(0))
                        names.append(c)
                cents = torch.nn.functional.normalize(torch.stack(cents), dim=-1)
                pred = names[int((cents @ torch.nn.functional.normalize(feat[i], dim=0)).argmax())]
                correct += pred == labels[i]
            out[f"{name}/{l}"] = correct / len(items)
    return out


# ---------------------------------------------------------------------------
# 6. Reinforcement learning on the same city design
# ---------------------------------------------------------------------------


def train_rl(model, tok, spec, design: CityDesign, out_dir, *, epochs=2, group=8, batch_size=16, lr=5e-5,
             kl=0.05, lora_r=16, lora_alpha=32, temperature=1.0, log=print):
    """GRPO-style training: for each prompt, sample ``group`` next tokens from the policy, reward 1 if the
    token is the correct letter, and push up the log-probability of above-average samples. The answer is a
    single token, so one forward pass gives the whole action distribution. The prompt stream is the
    supervised design's stream, repeated ``epochs`` times, so exposures per city scale the same way.
    Stabilisers: advantages are reward minus the group mean (no division by the group's spread), and an
    exact KL penalty to the base model's next-token distribution keeps the policy anchored."""
    import json
    import time
    from pathlib import Path

    from peft import LoraConfig, get_peft_model

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = replace(spec, chat=False)
    torch.manual_seed(design.seed)
    gen = torch.Generator().manual_seed(design.seed + 99)
    batches = []
    for epoch in range(epochs):
        items = design.training_items()
        Random(design.seed + 7919 * epoch).shuffle(items)
        batches.extend(items[i:i + batch_size] for i in range(0, len(items), batch_size))
    model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    device = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20))
    model.train()
    t0 = time.time()
    rewards = []
    with (out / "train_log.jsonl").open("w") as handle:
        for step, items in enumerate(batches, start=1):
            batch = encode_items(tok, spec, items).to(device)
            rows = torch.arange(len(items), device=device)
            logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                           use_cache=False).logits[rows, batch.prompt_len - 1].float()
            logp = (logits / temperature).log_softmax(-1)
            with torch.no_grad():
                with model.disable_adapter():
                    ref = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                                use_cache=False).logits[rows, batch.prompt_len - 1].float().log_softmax(-1)
                samples = torch.multinomial(logp.exp().cpu(), group, replacement=True, generator=gen).to(device)
                gold = batch.input_ids[rows, batch.prompt_len]
                reward = (samples == gold[:, None]).float()
                adv = reward - reward.mean(-1, keepdim=True)
            divergence = (logp.exp() * (logp - ref)).sum(-1).mean()
            loss = -(adv * logp.gather(-1, samples)).mean() + kl * divergence
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            rewards.append(reward.mean().item())
            if step % 50 == 0 or step == 1:
                handle.write(json.dumps({"step": step, "reward": sum(rewards[-50:]) / len(rewards[-50:]),
                                         "kl": round(divergence.item(), 4),
                                         "elapsed_s": round(time.time() - t0, 1)}) + "\n")
                handle.flush()
    model.save_pretrained(str(out / "adapter"))
    log(f"[rl seed {design.seed}] {len(batches)} steps, final reward {sum(rewards[-50:]) / 50:.2f} "
        f"({time.time() - t0:.0f}s)")
    return model
