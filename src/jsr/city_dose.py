"""City dose study: does practice on a task the model cannot yet do move the country out of J-space?

Task: second letter of the country where a (non-capital) city is located. Base accuracy is about
30% latently, although the model knows each city's country and can spell the country when given it.

Per country, two cities are trained and the rest are held out as siblings. Four blocks of 18
countries rotate through doses 0 / 16 / 64 / 256 (per trained city) across seeds, so each country
appears in each condition. Siblings test whether learning happened at the country level (transfer)
or only for the trained cue.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path
from random import Random

import torch

from jsr.city_pilot import CITIES, INSTRUCTION, LETTERS, TUNING_SHOTS, answer, swap_scores
from jsr.models import Handles, capture, encode_items
from jsr.p3 import _encode, _pack, _token, decode_answer
from jsr.projected_refit import ProjectedLens
from jsr.tasks import Item

CONDITIONS = ("dose0", "dose16", "dose64", "dose256")
DOSE = {"dose0": 0, "dose16": 16, "dose64": 64, "dose256": 256}
BLOCK = 18
N_COUNTRIES = BLOCK * len(CONDITIONS)
TRAINED_PER_COUNTRY = 2
LAYERS = tuple(range(5, 15))
SPLIT_SEED = 381
OPERATION = "second"
TEMPLATES = (
    ("The second letter of the name of the country where the city of ", " is located is"),
    ("Take the country where the city of ", " is located. The second letter of its name is"),
    ("Identify the country that contains the city of ", ". The second letter of that country's name is"),
)
TRAIN_TEMPLATES = (0, 1)
TEST_TEMPLATE = 2


def city_item(country: str, city: str, template: int) -> Item:
    left, right = TEMPLATES[template]
    prefix = INSTRUCTION + "".join(f"{left}{c}{right} {answer(k, OPERATION)}.\n" for k, c in TUNING_SHOTS)
    cue_start = len(prefix) + len(left) - 1
    return Item("city_dose", "transform", country, OPERATION, template, "", prefix + left + city + right,
                " " + answer(country, OPERATION), " " + country,
                {"cue": [cue_start, len(prefix) + len(left) + len(city)], "city": city})


def onehop_item(country: str) -> Item:
    left, right = "The second letter of the name of the country ", " is"
    prefix = "".join(f"{left}{k}{right} {answer(k, OPERATION)}.\n" for k, _ in TUNING_SHOTS)
    return Item("city_dose_onehop", "transform", country, OPERATION, 0, "", prefix + left + country + right,
                " " + answer(country, OPERATION), " " + country, {})


class CityDesign:
    def __init__(self, tok, seed: int):
        shots = {k for k, _ in TUNING_SHOTS}
        countries = [c for c in CITIES if c not in shots and len(CITIES[c]) >= TRAINED_PER_COUNTRY + 2
                     and len(tok(" " + c, add_special_tokens=False).input_ids) == 1]
        if len(countries) < N_COUNTRIES:
            raise ValueError(f"Need {N_COUNTRIES} countries, found {len(countries)}")
        Random(SPLIT_SEED).shuffle(countries)
        self.countries = countries[:N_COUNTRIES]
        self.seed = seed
        self.trained, self.siblings = {}, {}
        for i, country in enumerate(self.countries):
            cities = list(CITIES[country])
            Random(SPLIT_SEED * 31 + i).shuffle(cities)
            self.trained[country] = cities[:TRAINED_PER_COUNTRY]
            self.siblings[country] = cities[TRAINED_PER_COUNTRY:]

    def condition(self, country: str) -> str:
        i = self.countries.index(country)
        return CONDITIONS[(i // BLOCK + self.seed) % len(CONDITIONS)]

    def manifest(self):
        return {"seed": self.seed, "countries": self.countries, "trained": self.trained, "siblings": self.siblings,
                "conditions": {c: self.condition(c) for c in self.countries}}

    def training_items(self):
        items = []
        for country in self.countries:
            n = DOSE[self.condition(country)]
            for city in self.trained[country]:
                for template in TRAIN_TEMPLATES:
                    items.extend([city_item(country, city, template)] * (n // len(TRAIN_TEMPLATES)))
        return items

    def stream(self, batch_size):
        items = self.training_items()
        Random(self.seed).shuffle(items)
        return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]

    def eval_items(self):
        rows = []
        for country in self.countries:
            for role, cities in (("trained", self.trained[country]), ("sibling", self.siblings[country])):
                rows.extend((role, city_item(country, city, TEST_TEMPLATE)) for city in cities)
        return rows

    def assignment(self, items):
        """Partners from untrained countries with a different answer letter; an uninvolved country pair."""
        pool = [j for j, it in enumerate(items) if self.condition(it.entity) == "dose0"]
        partners, unrelated = [], []
        for n, item in enumerate(items):
            rng = Random(self.seed * 7919 + n)
            options = [j for j in pool if items[j].entity != item.entity and items[j].answer != item.answer]
            rng.shuffle(options)
            first = options[0]
            second = next((j for j in options[1:] if items[j].entity != items[first].entity
                           and items[j].answer != items[first].answer), options[1])
            partners.append((first, second))
            banned = {item.entity, items[first].entity, items[second].entity}
            unrelated.append(tuple(rng.sample([c for c in self.countries if c not in banned], 2)))
        return partners, unrelated


@torch.inference_mode()
def behaviour(model, tok, items, device, batch_size=24):
    letter_ids = [_token(tok, " " + x) for x in LETTERS]
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        ids, mask = _pack([tok(it.prefix, add_special_tokens=True).input_ids for it in chunk], tok.pad_token_id,
                          device, left=True)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, -1].float()
        gen = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=3,
                             pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
        for row, text in zip(logits[:, letter_ids], texts):
            first = text.split()[0].strip(".") if text.split() else ""
            out.append({"prediction": first, "letters": [round(float(v), 4) for v in row]})
    return out


@torch.inference_mode()
def readout_ranks(model, tok, spec, lens, items, layers, device, batch_size=12):
    handles = Handles(model)
    jacobians = {l: lens.jacobians[l].to(device=device, dtype=torch.float32) for l in layers}
    ranks = []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        encoded = [_encode(tok, spec, it, it.answer, it.answer) for it in chunk]
        ids, mask = _pack([e[0] for e in encoded], tok.pad_token_id, device)
        with capture(handles, layers) as store:
            model(input_ids=ids, attention_mask=mask, use_cache=False)
        for n, (it, (_, cue)) in enumerate(zip(chunk, encoded)):
            target = _token(tok, " " + it.entity)
            per_layer = {}
            for layer in layers:
                logits = handles.unembed(store[layer][n].float()[cue] @ jacobians[layer].T).float()
                per_layer[layer] = int(((logits > logits[:, target, None]).sum(-1) + 1).min())
            ranks.append(per_layer)
        del store
    return ranks


def evaluate(model, tok, spec, lens, design: CityDesign, *, layers=LAYERS):
    was_training = model.training
    model.eval()
    spec = replace(spec, chat=False)
    device = next(model.parameters()).device
    entries = design.eval_items()
    items = [it for _, it in entries]
    partners, unrelated = design.assignment(items)
    rows = swap_scores(model, tok, spec, lens, items, partners, unrelated, layers=layers, seed=design.seed)
    beh = behaviour(model, tok, items, device)
    ranks = readout_ranks(model, tok, spec, lens, items, layers, device)
    for (role, item), row, b, r in zip(entries, rows, beh, ranks):
        row.update(country=item.entity, city=item.meta["city"], role=role, condition=design.condition(item.entity),
                   gold=item.answer.strip(), prediction=b["prediction"], letters=b["letters"], readout_rank=r,
                   correct=b["prediction"] == item.answer.strip())
    onehop = behaviour(model, tok, [onehop_item(c) for c in design.countries], device)
    for country, b in zip(design.countries, onehop):
        b.update(country=country, condition=design.condition(country), gold=answer(country, OPERATION))
    if was_training:
        model.train()
    return {"rows": rows, "onehop": onehop}


def train_and_evaluate(model, tok, spec, lens, design: CityDesign, out_dir, *, batch_size=16, lr=2e-4, lora_r=16,
                       lora_alpha=32, checkpoint_fractions=(0.125, 0.25, 0.5, 1.0), layers=LAYERS, log=print):
    from peft import LoraConfig, get_peft_model

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "design.json").write_text(json.dumps(design.manifest(), indent=1))
    torch.manual_seed(design.seed)
    spec = replace(spec, chat=False)
    batches = design.stream(batch_size)
    steps = len(batches)
    checkpoints = sorted({max(1, math.ceil(f * steps)) for f in checkpoint_fractions})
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
        acc = {role: sum(r["correct"] for r in result["rows"] if r["role"] == role)
               / max(1, sum(r["role"] == role for r in result["rows"])) for role in ("trained", "sibling")}
        log(f"[city seed {design.seed}] step {step}: accuracy {acc} ({time.time() - t0:.0f}s)")

    checkpoint(0)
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
                handle.write(json.dumps({"step": step, "loss": loss.item(), "elapsed_s": round(time.time() - t0, 1)}) + "\n")
                handle.flush()
            if step in checkpoints:
                checkpoint(step)
    return {"steps": steps, "checkpoints": checkpoints, "examples": sum(len(b) for b in batches)}
