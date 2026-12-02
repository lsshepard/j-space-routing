"""Within-adapter dose-response test: does practice move the country out of J-space?

Each adapter mixes several conditions, assigned per country, so global effects of fine-tuning
are shared. Six blocks of twelve countries rotate through the conditions across six seeds.

- ``main`` adapters: untrained, consistent practice at doses 8 / 64 / 384, varied practice
  (first letter plus language), and one-hop practice ("first letter of Peru").
- ``cf`` adapters: counterfactual capital-to-letter mappings at doses 64 and 384, with the
  one-hop "first letter of Peru -> P" trained at the same dose so that only a capital-level
  lookup can produce the counterfactual letter. Kept apart so they cannot change routing
  in the main adapters.
"""
from __future__ import annotations

import json
import math
import string
import time
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random

import torch

from jsr.interventions import concept_directions, edit_layer, matched_edit, swap_delta
from jsr.models import Handles, capture, encode_items
from jsr.p3 import _encode, _pack, _token, decode_answer
from jsr.p3_geo import ADDITIONAL_ITEMS, F2_ITEMS, SHOTS, STUDY_EXCLUSIONS, GeoProblem, geography_item, validate_item
from jsr.projected_refit import ProjectedLens
from jsr.tasks import Item

KINDS = {
    "main": ("dose0", "dose8", "dose64", "dose384", "varied384", "onehop384"),
    "cf": ("cf64", "cf384", "dose0", "dose0", "dose0", "dose0"),
}
DOSE = {"dose0": 0, "dose8": 8, "dose64": 64, "dose384": 384, "varied384": 384, "onehop384": 384,
        "cf64": 64, "cf384": 384}
BLOCKS = 6
BLOCK = 12
N_COUNTRIES = BLOCKS * BLOCK
TRAIN_TEMPLATES = (0, 1)
TEST_TEMPLATES = (2, 3)
LAYERS = tuple(range(5, 15))
SPLIT_SEED = 381
SEEDS = tuple(range(BLOCKS))
LETTERS = tuple(string.ascii_uppercase)
ONEHOP = (("The first letter of the name of the country ", " is"),
          ("Take the country ", ". The first letter of its name is"),
          ("Identify the country ", ". The first letter in that country's name is"),
          ("Use this country: ", ". Give the first letter of the country name:"))
SIBLING = ("The first letter of the name of the country where the city of ", " is located is")
SIBLING_SHOTS = (("France", "Lyon"), ("Japan", "Osaka"))
# Well-known non-capital cities, used only as a lens-free transfer test.
SIBLINGS = {
    "Peru": "Arequipa", "Brazil": "São Paulo", "Germany": "Munich", "Italy": "Milan", "China": "Shanghai",
    "Russia": "Saint Petersburg", "Greece": "Thessaloniki", "Turkey": "Istanbul", "Poland": "Kraków",
    "Netherlands": "Rotterdam", "Sweden": "Gothenburg", "Norway": "Bergen", "Finland": "Tampere",
    "Hungary": "Debrecen", "Egypt": "Alexandria", "Iran": "Isfahan", "Thailand": "Chiang Mai",
    "Vietnam": "Ho Chi Minh City", "Spain": "Barcelona", "Portugal": "Porto", "Denmark": "Aarhus",
    "Ukraine": "Lviv", "Romania": "Cluj-Napoca", "Austria": "Salzburg", "Argentina": "Mendoza",
    "Chile": "Valparaíso", "Colombia": "Medellín", "Cuba": "Santiago de Cuba", "Venezuela": "Maracaibo",
    "Iceland": "Akureyri", "Croatia": "Rijeka", "Serbia": "Novi Sad", "Bulgaria": "Plovdiv",
    "Slovakia": "Košice", "Armenia": "Gyumri", "Georgia": "Batumi", "Pakistan": "Karachi",
    "Philippines": "Cebu City", "Malaysia": "Ipoh", "Iraq": "Basra", "Angola": "Huambo", "Bahrain": "Muharraq",
    "Belize": "Belize City", "Ecuador": "Guayaquil", "Fiji": "Nadi", "Ghana": "Kumasi",
    "Guatemala": "Quetzaltenango", "Guinea": "Kankan", "Honduras": "San Pedro Sula", "Jamaica": "Montego Bay",
    "Jordan": "Aqaba", "Kuwait": "Al Jahra", "Lebanon": "Sidon", "Liberia": "Gbarnga", "Libya": "Benghazi",
    "Nicaragua": "Matagalpa", "Nigeria": "Lagos", "Oman": "Salalah", "Panama": "Colón", "Qatar": "Al Wakrah",
    "Somalia": "Hargeisa", "Tunisia": "Sfax", "Uruguay": "Punta del Este", "Zambia": "Ndola",
    "Algeria": "Oran", "Bahamas": "Freeport", "Haiti": "Cap-Haïtien", "Morocco": "Casablanca",
    "Sudan": "Omdurman", "Zimbabwe": "Bulawayo", "Cyprus": "Limassol", "Ireland": "Cork",
    "Madagascar": "Toamasina", "Malta": "Sliema",
}


def onehop_item(country: str, template: int, answer: str | None = None) -> Item:
    left, right = ONEHOP[template]
    prefix = "".join(f"{left}{c}{right} {c[0]}.\n" for c, _, _ in SHOTS)
    return Item("p3_dose_onehop", "transform", country, "first_letter", template, "",
                prefix + left + country + right, " " + (answer or country[0].upper()), " " + country, {})


def sibling_item(country: str) -> Item:
    left, right = SIBLING
    prefix = "".join(f"{left}{city}{right} {c[0]}.\n" for c, city in SIBLING_SHOTS)
    return Item("p3_dose_sibling", "transform", country, "first_letter", 0, "",
                prefix + left + SIBLINGS[country] + right, " " + country[0].upper(), " " + country, {})


def twohop_item(triple, rule="first_letter", template=0, answer=None) -> Item:
    item = geography_item(GeoProblem(*triple, rule), template)
    return item if answer is None else replace(item, answer=" " + answer)


def eligible_countries(tok):
    eligible = []
    for triple in (*F2_ITEMS, *ADDITIONAL_ITEMS):
        if triple[0] in STUDY_EXCLUSIONS or triple[0] not in SIBLINGS:
            continue
        try:
            for rule in ("first_letter", "language"):
                for template in (*TRAIN_TEMPLATES, *TEST_TEMPLATES):
                    validate_item(tok, twohop_item(triple, rule, template))
            for template in range(len(ONEHOP)):
                validate_item(tok, onehop_item(triple[0], template))
            validate_item(tok, sibling_item(triple[0]))
        except ValueError:
            continue
        eligible.append(triple)
    return eligible


@dataclass(frozen=True)
class DoseDesign:
    countries: tuple[tuple[str, str, str], ...]
    seed: int
    kind: str
    cf_letters: tuple[str, ...]

    @classmethod
    def build(cls, tok, seed: int, kind: str = "main"):
        eligible = eligible_countries(tok)
        if len(eligible) < N_COUNTRIES:
            raise ValueError(f"Need {N_COUNTRIES} eligible countries, found {len(eligible)}")
        Random(SPLIT_SEED).shuffle(eligible)
        countries = tuple(tuple(t) for t in eligible[:N_COUNTRIES])
        letters = sorted({c[0][0].upper() for c in countries})
        cf = tuple(Random(SPLIT_SEED * 1000 + i).choice([x for x in letters if x != c[0][0].upper()])
                   for i, c in enumerate(countries))
        design = cls(countries, seed, kind, cf)
        for i, triple in enumerate(countries):
            validate_item(tok, twohop_item(triple, answer=cf[i]))
        return design

    @classmethod
    def from_manifest(cls, data):
        return cls(tuple(tuple(c) for c in data["countries"]), data["seed"], data["kind"], tuple(data["cf_letters"]))

    def manifest(self):
        return {"countries": [list(c) for c in self.countries], "seed": self.seed, "kind": self.kind,
                "cf_letters": list(self.cf_letters), "conditions": [self.condition(i) for i in range(len(self.countries))]}

    def condition(self, i: int) -> str:
        return KINDS[self.kind][(i // BLOCK + self.seed) % BLOCKS]

    def true_letter(self, i: int) -> str:
        return self.countries[i][0][0].upper()

    def expected(self, i: int, step: int) -> str:
        if step > 0 and self.condition(i).startswith("cf"):
            return self.cf_letters[i]
        return self.true_letter(i)

    def training_items(self) -> list[Item]:
        items = []
        for i, triple in enumerate(self.countries):
            condition = self.condition(i)
            for template in TRAIN_TEMPLATES:
                for _ in range(DOSE[condition] // len(TRAIN_TEMPLATES)):
                    if condition == "onehop384":
                        items.append(onehop_item(triple[0], template))
                    elif condition.startswith("cf"):
                        items.append(twohop_item(triple, template=template, answer=self.cf_letters[i]))
                        items.append(onehop_item(triple[0], template))
                    else:
                        items.append(twohop_item(triple, template=template))
                        if condition == "varied384":
                            items.append(twohop_item(triple, "language", template))
        return items

    def stream(self, batch_size: int):
        items = self.training_items()
        Random(self.seed).shuffle(items)
        return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]

    def partners(self) -> list[tuple[int, int]]:
        """Two swap partners per country from the untrained blocks, with distinct answers."""
        pool = [i for i in range(len(self.countries)) if self.condition(i) == "dose0"]
        result = []
        for i in range(len(self.countries)):
            banned = {self.true_letter(i), self.cf_letters[i]}
            options = [j for j in pool if j != i and self.true_letter(j) not in banned]
            Random(self.seed * 7919 + i).shuffle(options)
            first = options[0]
            second = next((j for j in options[1:] if self.true_letter(j) != self.true_letter(first)), options[1])
            result.append((first, second))
        return result

    def unrelated(self, partners) -> list[tuple[int, int]]:
        """A pair of uninvolved countries for a structured swap control."""
        result = []
        for i, pair in enumerate(partners):
            options = [j for j in range(len(self.countries)) if j != i and j not in pair]
            result.append(tuple(Random(self.seed * 104729 + i).sample(options, 2)))
        return result

    def eval_items(self, step: int) -> list[tuple[int, Item]]:
        return [(i, twohop_item(triple, template=t, answer=self.expected(i, step)))
                for t in TEST_TEMPLATES for i, triple in enumerate(self.countries)]


def _round(values):
    return [round(float(v), 4) for v in values]


@torch.inference_mode()
def score_behaviour(model, tok, items, letter_ids, device, batch_size=24):
    """Greedy answer and the 26 capital-letter logits for each prompt."""
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        rows = [tok(it.prefix, add_special_tokens=True).input_ids for it in chunk]
        ids, mask = _pack(rows, tok.pad_token_id, device, left=True)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, -1].float()
        gen = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=4,
                             pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
        for item, row, text in zip(chunk, logits[:, letter_ids], texts):
            out.append({"country": item.entity, "template": item.template, "prediction": decode_answer(text, False),
                        "letters": _round(row)})
    return out


@torch.inference_mode()
def score_battery(model, tok, spec, lens, design: DoseDesign, step: int, *, layers=LAYERS,
                  batch_size=12, readout=False, seed=0):
    """Swaps, structured controls, ablation and patching at the capital cue, plus behaviour checks."""
    was_training = model.training
    model.eval()
    spec = replace(spec, chat=False)
    handles = Handles(model)
    device = next(model.parameters()).device
    entries = design.eval_items(step)
    partners = design.partners()
    unrelated = design.unrelated(partners)
    letter_ids = [_token(tok, " " + x) for x in LETTERS]
    letter_pos = {t: k for k, t in enumerate(letter_ids)}
    country_ids = [_token(tok, " " + c[0]) for c in design.countries]

    rows, encoded, index = [], [], {}
    for n, (i, item) in enumerate(entries):
        foils = [" " + design.expected(j, step) for j in partners[i]]
        ids, cue = _encode(tok, spec, item, item.answer, foils[0])
        _encode(tok, spec, item, item.answer, foils[1])
        encoded.append((ids, cue))
        index[(i, item.template)] = n
        rows.append({"country": design.countries[i][0], "index": i, "condition": design.condition(i),
                     "template": item.template, "expected": item.answer.strip(), "true": design.true_letter(i),
                     "gold_id": _token(tok, item.answer), "foil_ids": [_token(tok, f) for f in foils],
                     "partners": list(partners[i]), "unrelated": list(unrelated[i]), "layers": {}})

    behaviour = score_behaviour(model, tok, [item for _, item in entries], letter_ids, device)
    for row, b in zip(rows, behaviour):
        row["prediction"] = b["prediction"]
        row["correct"] = b["prediction"] == row["expected"]
        row["clean_letters"] = b["letters"]

    d = handles.d_model
    if readout and not isinstance(lens, ProjectedLens):
        jacobians = {layer: lens.jacobians[layer].to(device=device, dtype=torch.float32) for layer in layers}
    last_cue = {layer: torch.zeros(len(rows), d, device=device) for layer in layers}
    cue_sum = {layer: torch.zeros(d, device=device) for layer in layers}
    cue_count = 0
    for start in range(0, len(rows), batch_size):
        chunk = encoded[start:start + batch_size]
        ids, mask = _pack([e[0] for e in chunk], tok.pad_token_id, device)
        with capture(handles, layers) as store:
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        last = mask.sum(1) - 1
        for n, (row, (_, cue)) in enumerate(zip(rows[start:start + batch_size], chunk)):
            lp = logits[n, last[n]].float().log_softmax(-1)
            row["clean_logprob"] = round(float(lp[row["gold_id"]]), 4)
            for layer in layers:
                h = store[layer][n].float()
                last_cue[layer][start + n] = h[cue[-1]]
                cue_sum[layer] += h[cue].sum(0)
                if readout and not isinstance(lens, ProjectedLens):
                    lens_logits = handles.unembed(h[cue] @ jacobians[layer].T).float()
                    target = lens_logits[:, country_ids[row["index"]]]
                    row.setdefault("readout_rank", {})[layer] = int(((lens_logits > target[:, None]).sum(-1) + 1).min())
            cue_count += len(cue)
        del store, logits

    all_ids = sorted({*country_ids, *letter_ids})
    pos = {t: k for k, t in enumerate(all_ids)}
    letter_index = torch.tensor(letter_ids, device=device)
    for layer in layers:
        vectors = concept_directions(handles, lens, layer, all_ids)
        countries = vectors[[pos[t] for t in country_ids]]
        inverse = torch.linalg.pinv(countries.T)
        mean_coords = (cue_sum[layer] / cue_count) @ inverse.T
        generator = torch.Generator().manual_seed(seed * 1000 + 1717 + layer)
        for start in range(0, len(rows), batch_size):
            chunk_rows = rows[start:start + batch_size]
            chunk = encoded[start:start + batch_size]
            ids, mask = _pack([e[0] for e in chunk], tok.pad_token_id, device)
            b = torch.arange(len(chunk), device=device)
            last = mask.sum(1) - 1
            lengths = [len(e[1]) for e in chunk]
            width = max(lengths)
            cue = torch.tensor([e[1] + [0] * (width - len(e[1])) for e in chunk], device=device)
            cue_mask = torch.arange(width, device=device)[None] < torch.tensor(lengths, device=device)[:, None]
            last_pos = torch.tensor([e[1][-1] for e in chunk], device=device)
            gold = torch.tensor([r["gold_id"] for r in chunk_rows], device=device)
            own = torch.tensor([pos[country_ids[r["index"]]] for r in chunk_rows], device=device)

            def run(edit):
                with edit_layer(handles, layer, edit):
                    return model(input_ids=ids, attention_mask=mask, use_cache=False).logits[b, last].float()

            def at_cue(h, delta_fn):
                x = h[b[:, None], cue].float()
                y = torch.where(cue_mask[..., None], x + delta_fn(x), x)
                out = h.clone()
                out[b[:, None], cue] = y.to(h.dtype)
                return out, (y - x)

            def summary(logits, foil):
                """Gold logit, foil logit, mean logit of the other 24 letters."""
                letters = logits[:, letter_index]
                keep = torch.ones_like(letters, dtype=torch.bool)
                for t in (gold, foil):
                    k = torch.tensor([letter_pos.get(int(x), -1) for x in t], device=device)
                    valid = k >= 0
                    keep[b[valid], k[valid]] = False
                ref = (letters * keep).sum(-1) / keep.sum(-1)
                return torch.stack((logits[b, gold], logits[b, foil], ref), -1)

            results = {}
            for k in range(2):
                partner = torch.tensor([pos[country_ids[r["partners"][k]]] for r in chunk_rows], device=device)
                foil = torch.tensor([r["foil_ids"][k] for r in chunk_rows], device=device)
                pair = vectors[torch.stack((own, partner), -1)]
                other = vectors[torch.tensor([[pos[country_ids[x]] for x in r["unrelated"]] for r in chunk_rows],
                                             device=device)]
                answers = vectors[torch.stack((gold.new_tensor([pos[r["gold_id"]] for r in chunk_rows]),
                                               gold.new_tensor([pos[r["foil_ids"][k]] for r in chunk_rows])), -1)]
                realized = {}

                def swap(basis, key):
                    def edit(h):
                        out, delta = at_cue(h, lambda x: swap_delta(x, basis))
                        realized[key] = delta
                        return out
                    return edit

                def random_edit(h):
                    gaussian = torch.randn(h[b[:, None], cue].shape, generator=generator).to(device)
                    return at_cue(h, lambda x: matched_edit(x, realized["concept"], gaussian).float() - x)[0]

                donor = torch.stack([last_cue[layer][index[(r["partners"][k], r["template"])]] for r in chunk_rows])

                def patch(project):
                    def edit(h):
                        x = h[b, last_pos].float()
                        delta = donor - x
                        if project:
                            delta = ((delta[:, None] @ torch.linalg.pinv(pair)) @ pair)[:, 0]
                        out = h.clone()
                        out[b, last_pos] = (x + delta).to(h.dtype)
                        return out
                    return edit

                clean = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[b, last].float() if k == 0 else clean
                results.setdefault("clean", []).append(summary(clean, foil))
                edits = {"concept": swap(pair, "concept"), "random": random_edit, "unrelated": swap(other, "unrelated"),
                         "answer": swap(answers, "answer"), "patch_full": patch(False), "patch_j": patch(True)}
                for key, edit in edits.items():
                    results.setdefault(key, []).append(summary(run(edit), foil))
                results.setdefault("concept_norm", []).append(
                    (realized["concept"].norm(dim=-1) * cue_mask).sum(-1) / cue_mask.sum(-1))

            ablated = {}

            def ablate(h):
                out, ablated["delta"] = at_cue(h, lambda x: (mean_coords - x @ inverse.T) @ countries)
                return out

            def ablate_random(h):
                gaussian = torch.randn(h[b[:, None], cue].shape, generator=generator).to(device)
                return at_cue(h, lambda x: matched_edit(x, ablated["delta"], gaussian).float() - x)[0]

            single = {}
            for key, edit in (("ablate", ablate), ("ablate_random", ablate_random)):
                logits = run(edit)
                lp = logits.log_softmax(-1)
                single[key] = torch.stack((lp[b, gold], (logits.argmax(-1) == gold).float()), -1)

            for n, row in enumerate(chunk_rows):
                row["layers"][layer] = {
                    **{key: [_round(v[n]) for v in values] for key, values in results.items() if key != "concept_norm"},
                    **{key: _round(value[n]) for key, value in single.items()},
                    "concept_norm": _round([v[n] for v in results["concept_norm"]])}

    extra = {}
    if readout:
        onehop = [onehop_item(c[0], t) for t in TEST_TEMPLATES for c in design.countries]
        extra["onehop"] = score_behaviour(model, tok, onehop, letter_ids, device)
        extra["sibling"] = score_behaviour(model, tok, [sibling_item(c[0]) for c in design.countries], letter_ids, device)
    if was_training:
        model.train()
    return rows, extra


def train_and_evaluate(model, tok, spec, lens, design: DoseDesign, out_dir, *, batch_size=16, lr=2e-4,
                       lora_r=16, lora_alpha=32, checkpoint_fractions=(0.125, 0.25, 0.5, 1.0), layers=LAYERS,
                       eval_batch_size=12, refit=None, refit_step0=None, log=print):
    """Train one adapter on the design's mixed stream and evaluate at step 0 and each checkpoint.

    ``refit`` is an optional callable (plain model) -> lens for a refitted endpoint evaluation and
    ``refit_step0`` the matching lens fitted on the base model. Refitting merges the adapter, so the
    endpoint refit runs last, on the merged model.
    """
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

    def evaluate(step, lens_used, name, scored=None):
        path = out / f"{name}-step-{step}.json"
        if path.exists():
            return
        t0 = time.time()
        rows, extra = score_battery(scored if scored is not None else model, tok, spec, lens_used, design, step,
                                    layers=layers, batch_size=eval_batch_size, readout=name == "original",
                                    seed=design.seed)
        path.write_text(json.dumps({"step": step, "lens": name, "seed": design.seed, "kind": design.kind,
                                    "rows": rows, **extra}))
        acc = sum(r["correct"] for r in rows) / len(rows)
        log(f"[{design.kind} seed {design.seed}] eval {name} step {step}: accuracy={acc:.3f} ({time.time() - t0:.0f}s)")

    evaluate(0, lens, "original")
    if refit_step0 is not None:
        evaluate(0, refit_step0, "refit")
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
                model.save_pretrained(str(out / f"ckpt-{step}"))
                evaluate(step, lens, "original")
    if refit is not None and not (out / f"refit-step-{steps}.json").exists():
        merged = model.merge_and_unload()
        evaluate(steps, refit(merged), "refit", scored=merged)
    return {"steps": steps, "checkpoints": checkpoints, "examples": sum(len(x) for x in batches)}
