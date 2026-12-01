"""Frozen factorial geography design, with repetition assigned within models."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from itertools import product
from random import Random

from jsr.models import MODELS
from jsr.p3 import LAYERS, MODEL
from jsr.p3_geo import (STUDY_TEST_TEMPLATES, TRAIN_TEMPLATES, GeographyDesign, geography_foils,
                        geography_item, make_study_design, validate_item)
from jsr.tasks import Item

STUDY_ID = "geography-factorial-llama31-v1"
DESIGN_KIND = "factorial_geography"
CONDITIONS = ("low-variety", "high-variety")
AUXILIARY = ("language", "continent")
CODES = ("Blue", "Green", "Red", "Gold")
LABELS = ("low_repetition", "high_repetition")
PROMPTS_PER_SWEEP = {"practiced": 64, "auxiliary": 64, "new_country": 48}
GATES = {"continent_accuracy_per_wording": 0.85, "continent_swap_pooled_logits": 1.0,
         "continent_swap_pooled_ci_lower": 0.0, "filler_accuracy_per_wording": 0.95,
         "short_trial_letter_accuracy_by_dose": 0.85, "short_trial_max_accuracy_drop_by_dose": 0.10}

# Broad geographic regions from UN Statistics Division M49 (overview, English).
_REGION_GROUPS = {
    "Africa": "Algeria Angola Benin Botswana Egypt Gabon Gambia Ghana Guinea Kenya Liberia Libya Madagascar Malawi Mauritania Morocco Mozambique Namibia Nigeria Senegal Somalia Sudan Tanzania Togo Tunisia Zambia Zimbabwe",
    "Americas": "Argentina Bahamas Barbados Belize Brazil Chile Colombia Cuba Dominica Ecuador Grenada Guatemala Guyana Haiti Honduras Jamaica Nicaragua Panama Peru Suriname Uruguay Venezuela",
    "Asia": "Armenia Azerbaijan Bahrain Bangladesh Brunei Cambodia China Georgia Iran Iraq Jordan Kuwait Laos Lebanon Malaysia Mongolia Nepal Oman Pakistan Philippines Qatar Tajikistan Thailand Turkey Turkmenistan Uzbekistan Vietnam",
    "Europe": "Albania Andorra Austria Belarus Bulgaria Croatia Czechia Denmark Estonia Finland Germany Greece Hungary Iceland Ireland Italy Latvia Liechtenstein Lithuania Luxembourg Malta Netherlands Norway Poland Portugal Romania Russia Serbia Slovakia Slovenia Spain Sweden Ukraine",
    "Oceania": "Fiji Kiribati Palau Samoa Tonga Tuvalu Vanuatu",
}
REGIONS = {country: region for region, names in _REGION_GROUPS.items() for country in names.split()}
# Use regional labels deterministically, and omit convention-sensitive assignments for training.
AMBIGUOUS = {"Armenia", "Azerbaijan", "Cyprus", "Egypt", "Georgia", "Russia", "Turkey"}


def filler_item(problem, template, code):
    lead, suffix = (("Capital ", ". Copy its supplied code"),
                    ("Look at the entry for ", ". Repeat its supplied code"))[template]
    examples = f"{lead}Paris{suffix} Silver. Answer: Silver.\n{lead}Tokyo{suffix} White. Answer: White.\n"
    prefix = f"{examples}{lead}{problem.capital}{suffix} {code}. Answer:"
    return Item("p3_geography_filler", "transform", problem.country, "filler", template, "", prefix,
                " " + code, "", {"capital": problem.capital, "code": code})


@dataclass(frozen=True)
class FollowupDesign:
    geography: GeographyDesign
    assignment: int

    @classmethod
    def from_manifest(cls, data):
        return cls(GeographyDesign.from_manifest(data), data["assignment"])

    def manifest(self):
        return {**self.geography.manifest(), "design_kind": DESIGN_KIND, "assignment": self.assignment}

    def training_stream(self, condition, seed):
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown factorial condition: {condition}")
        items = []
        for index, problem in enumerate(self.geography.fixed):
            role = (index % 4) ^ self.assignment
            repeats = 4 if role & 1 else 2
            aux = AUXILIARY if condition == "high-variety" else (AUXILIARY[role >> 1],) * 2
            for t in TRAIN_TEMPLATES:
                fillers = [filler_item(problem, t, code) for code in CODES]
                letter = geography_item(problem, t)
                items.extend([letter] * repeats + fillers[:4 - repeats])
                items.extend(geography_item(replace(problem, rule=rule), t) for rule in aux)
                items.extend(fillers[2:])
        rng = Random(seed)
        while True:
            rng.shuffle(items)
            yield from items


def _geography(targets, novel, dev):
    auxiliary = [replace(p, rule=rule) for p in targets[:16] for rule in AUXILIARY]
    all_trained = [replace(p, rule=rule) for p in targets for rule in ("first_letter", *AUXILIARY)]
    return GeographyDesign(targets, all_trained,
                           {"practiced": targets, "auxiliary": auxiliary, "new_country": novel, "development": dev},
                           STUDY_TEST_TEMPLATES)


def make_plan(tok):
    seed = 8347
    previous = make_study_design(tok, 381)
    regions = {region for region in _REGION_GROUPS if len(tok(" " + region, add_special_tokens=False).input_ids) == 1}
    eligible = [replace(p, rule="first_letter", continent=REGIONS[p.country]) for p in previous.fixed
                if REGIONS.get(p.country) in regions and p.country not in AMBIGUOUS]
    Random(seed).shuffle(eligible)
    targets = eligible[:32]
    if len(targets) != 32:
        raise ValueError("Need 32 training countries with unambiguous UN regions")
    dev = [replace(p, continent=REGIONS[p.country]) for p in previous.evaluation["development"]
           if p.rule == "first_letter"]
    if len(dev) != 12 or {p.country for p in dev} & {p.country for p in targets}:
        raise ValueError("Need 12 disjoint development countries")
    design = _geography(targets, previous.evaluation["new_country"], dev)
    for problems in design.evaluation.values():
        geography_foils(problems, seed)
    for problem in (*design.varied, *[p for group in design.evaluation.values() for p in group],
                    *[replace(p, rule="continent") for p in dev]):
        for template in (*TRAIN_TEMPLATES, *STUDY_TEST_TEMPLATES):
            validate_item(tok, geography_item(problem, template))
    for problem in (*targets, *dev):
        for template, code in product(TRAIN_TEMPLATES, CODES):
            validate_item(tok, filler_item(problem, template, code))

    spec = MODELS[MODEL]
    seeds = list(range(12))
    return {"study_id": STUDY_ID, "design_kind": DESIGN_KIND, "model": MODEL, "model_revision": spec.model_revision,
            "lens_revision": spec.lens_revision, "layers": list(LAYERS), "checkpoints": [32, 64, 160, 384, 800],
            "training_seeds": seeds, "conditions": list(CONDITIONS), "split_seed": seed, "batch_size": 16,
            "refit_passages": 100, "fidelity_passages": 30, "prompts_per_sweep": PROMPTS_PER_SWEEP,
            "pilot_gates": GATES, "validation_jobs": 2,
            "manifest": [FollowupDesign(design, a).manifest() for a in range(4)],
            "jobs": [{"seed": s, "assignment": s % 4, "condition": c} for s, c in product(seeds, CONDITIONS)],
            "primary": {"test": "practiced", "operation": "first_letter", "lens": "original", "step": 800,
                        "contrasts": ["repetition", "variety", "interaction"], "minimum_meaningful_logits": 0.5}}


def pilot_design(plan):
    countries = FollowupDesign.from_manifest(plan["manifest"][0]).geography.evaluation["development"]
    return FollowupDesign(_geography(countries, [], countries), 0)


def plan_digest(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
