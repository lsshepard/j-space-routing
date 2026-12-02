"""Re-check of the city dose study (post hoc, exploratory).

Two checks, on retrained copies of the city adapters (the original adapters were not saved):

1. Trained-country partners. The original swap partners came only from untrained (dose0) countries,
   whose letter mapping fine-tuning damaged. Here every item is also swapped with partners from
   trained countries, whose letters the adapter learned. If the newly learned country -> letter
   mapping reads the country from its J-space directions, the swap should push towards the trained
   partner's letter, increasingly with dose. Both partner sets are scored on the same adapter.
2. Task-irrelevant readout. J-lens readout of the city's country at the city tokens in prompts that
   do not ask about the country. If the country reads out there as often as in the task, the cue
   readout reflects recognising the city, not use of the country by the task. A random other
   country's readout at the same positions gives the false-positive rate.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from random import Random

import torch

from jsr.city_dose import LAYERS, CityDesign, behaviour, onehop_item, readout_ranks, OPERATION
from jsr.city_pilot import answer, swap_scores
from jsr.models import Handles, capture, encode_items
from jsr.p3 import _pack, _token

IRRELEVANT = (
    ("I spent last summer in ", ", where the weather was"),
    ("The local newspaper in ", " reported that the new library"),
    ("Our train finally arrived in ", " late in the evening, and we"),
)


def trained_assignment(design: CityDesign, items):
    """Two partners per item from trained countries (any nonzero dose), each with a different answer letter."""
    pool = [j for j, it in enumerate(items) if design.condition(it.entity) != "dose0"]
    partners, unrelated = [], []
    for n, item in enumerate(items):
        rng = Random(design.seed * 104729 + n)
        options = [j for j in pool if items[j].entity != item.entity and items[j].answer != item.answer]
        rng.shuffle(options)
        first = options[0]
        second = next(j for j in options[1:] if items[j].entity != items[first].entity
                      and items[j].answer != items[first].answer)
        partners.append((first, second))
        banned = {item.entity, items[first].entity, items[second].entity}
        unrelated.append(tuple(rng.sample([c for c in design.countries if c not in banned], 2)))
    return partners, unrelated


def other_country(design: CityDesign, country: str, salt: int) -> str:
    rng = Random(design.seed * 7 + salt)
    return rng.choice([c for c in design.countries if c != country])


@torch.inference_mode()
def irrelevant_readout(model, tok, lens, design: CityDesign, device, layers=LAYERS, batch_size=12):
    """Best rank (over city tokens and layers' minimum per layer) of own and of a random other country."""
    handles = Handles(model)
    jacobians = {l: lens.jacobians[l].to(device=device, dtype=torch.float32) for l in layers}
    prompts = []
    for i, country in enumerate(design.countries):
        for role, cities in (("trained", design.trained[country]), ("sibling", design.siblings[country])):
            for city in cities:
                for t, (left, right) in enumerate(IRRELEVANT):
                    text = left + city + right
                    enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
                    start, stop = len(left), len(left) + len(city)
                    cue = [k for k, (lo, hi) in enumerate(enc.offset_mapping) if lo < stop and hi > start]
                    prompts.append({"country": country, "city": city, "role": role, "template": t,
                                    "other": other_country(design, country, i * 31 + t),
                                    "ids": enc.input_ids, "cue": cue})
    rows = []
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s:s + batch_size]
        ids, mask = _pack([p["ids"] for p in chunk], tok.pad_token_id, device)
        with capture(handles, layers) as store:
            model(input_ids=ids, attention_mask=mask, use_cache=False)
        for n, p in enumerate(chunk):
            targets = {"own": _token(tok, " " + p["country"]), "other": _token(tok, " " + p["other"])}
            ranks = {k: {} for k in targets}
            for layer in layers:
                logits = handles.unembed(store[layer][n].float()[p["cue"]] @ jacobians[layer].T).float()
                for k, t in targets.items():
                    ranks[k][layer] = int(((logits > logits[:, t, None]).sum(-1) + 1).min())
            rows.append({k: p[k] for k in ("country", "city", "role", "template", "other")} | {"ranks": ranks})
        del store
    return rows


@torch.inference_mode()
def task_other_readout(model, tok, spec, lens, design, items, device, layers=LAYERS):
    """Readout rank of a random other country at the city tokens of the task prompts (false-positive rate)."""
    swapped = [replace(it, entity=other_country(design, it.entity, n)) for n, it in enumerate(items)]
    return readout_ranks(model, tok, spec, lens, swapped, layers, device)


def evaluate(model, tok, spec, lens, design: CityDesign, *, layers=LAYERS):
    model.eval()
    spec = replace(spec, chat=False)
    device = next(model.parameters()).device
    entries = design.eval_items()
    items = [it for _, it in entries]
    sets = {"untrained_partners": design.assignment(items), "trained_partners": trained_assignment(design, items)}
    swaps = {name: swap_scores(model, tok, spec, lens, items, p, u, layers=layers, seed=design.seed)
             for name, (p, u) in sets.items()}
    beh = behaviour(model, tok, items, device)
    own = readout_ranks(model, tok, spec, lens, items, layers, device)
    other = task_other_readout(model, tok, spec, lens, design, items, device, layers)
    rows = []
    for n, ((role, item), b) in enumerate(zip(entries, beh)):
        partner_info = {name: [items[j].entity for j in sets[name][0][n]] for name in sets}
        rows.append({"country": item.entity, "city": item.meta["city"], "role": role,
                     "condition": design.condition(item.entity), "gold": item.answer.strip(),
                     "prediction": b["prediction"], "letters": b["letters"],
                     "correct": b["prediction"] == item.answer.strip(),
                     "readout_rank": own[n], "readout_other_rank": other[n], "partners": partner_info,
                     "swaps": {name: swaps[name][n]["layers"] for name in sets}})
    onehop = behaviour(model, tok, [onehop_item(c) for c in design.countries], device)
    for country, b in zip(design.countries, onehop):
        b.update(country=country, condition=design.condition(country), gold=answer(country, OPERATION))
    irrelevant = irrelevant_readout(model, tok, lens, design, device, layers)
    for r in irrelevant:
        r["condition"] = design.condition(r["country"])
    return {"rows": rows, "onehop": onehop, "irrelevant": irrelevant}


def train_and_recheck(model, tok, spec, lens, design: CityDesign, out_dir, *, batch_size=16, lr=2e-4, lora_r=16,
                      lora_alpha=32, layers=LAYERS, log=print):
    """Same training as the city study (seed, stream, LoRA, optimiser), evaluated at step 0 and the endpoint only."""
    from peft import LoraConfig, get_peft_model

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "design.json").write_text(json.dumps(design.manifest(), indent=1))
    torch.manual_seed(design.seed)
    spec = replace(spec, chat=False)
    batches = design.stream(batch_size)
    steps = len(batches)
    model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    device = next(model.parameters()).device

    def checkpoint(step):
        path = out / f"eval-step-{step}.json"
        if path.exists():
            return
        t0 = time.time()
        result = evaluate(model, tok, spec, lens, design, layers=layers)
        path.write_text(json.dumps({"step": step, "seed": design.seed, **result}))
        acc = sum(r["correct"] for r in result["rows"]) / len(result["rows"])
        log(f"[recheck seed {design.seed}] step {step}: accuracy {acc:.3f} ({time.time() - t0:.0f}s)")

    checkpoint(0)
    adapter = out / "adapter"
    if not (adapter / "adapter_config.json").exists():
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20))
        model.train()
        t0 = time.time()
        with (out / "train_log.jsonl").open("a") as handle:
            for step, items in enumerate(batches, start=1):
                batch = encode_items(tok, spec, items).to(device)
                loss = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, labels=batch.labels,
                             use_cache=False).loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if step % 25 == 0 or step == 1:
                    handle.write(json.dumps({"step": step, "loss": loss.item(),
                                             "elapsed_s": round(time.time() - t0, 1)}) + "\n")
                    handle.flush()
        model.save_pretrained(str(adapter))
        log(f"[recheck seed {design.seed}] trained {steps} steps, adapter saved")
    else:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(model, load_file(str(adapter / "adapter_model.safetensors")))
    checkpoint(steps)
    return {"steps": steps}
