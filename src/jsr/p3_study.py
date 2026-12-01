"""Frozen design and seed-by-country inference for the geography study."""
from __future__ import annotations

from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from jsr.models import MODELS
from jsr.p3 import LAYERS, MODEL
from jsr.p3_analyze import changes, read_run
from jsr.p3_geo import make_study_design

STUDY_ID = "geography-llama31-v1"
SPLIT_SEED = 381
TRAINING_SEEDS = tuple(range(12))
CHECKPOINTS = (12, 48, 120, 300, 600)
CONDITIONS = ("fixed", "resampled", "control")
PROMPTS_PER_SWEEP = {"practiced": 64, "held_operation": 32, "matched_exposure": 32, "new_country": 48}


def make_plan(tok):
    spec = MODELS[MODEL]
    return {"study_id": STUDY_ID, "model": MODEL, "model_revision": spec.model_revision,
            "lens_revision": spec.lens_revision, "layers": list(LAYERS), "checkpoints": list(CHECKPOINTS),
            "training_seeds": list(TRAINING_SEEDS), "conditions": list(CONDITIONS), "split_seed": SPLIT_SEED,
            "batch_size": 16, "refit_passages": 100, "fidelity_passages": 30,
            "manifest": [make_study_design(tok, SPLIT_SEED, flip=bool(flip)).manifest() for flip in range(2)],
            "jobs": [{"seed": seed, "assignment": seed % 2, "condition": condition}
                     for seed, condition in product(TRAINING_SEEDS, CONDITIONS)],
            "primary": {"test": "practiced", "operation": "first_letter", "lens": "original", "step": 600,
                        "contrast": "fixed_minus_varied", "minimum_meaningful_logits": 0.5}}


def job_name(job):
    return f"{job['condition']}-seed-{job['seed']:02d}"


def _country_contrast(left, right, lens):
    l = changes(*left, lens, "practiced")
    r = changes(*right, lens, "practiced")
    if l.keys() != r.keys():
        raise ValueError("Paired runs used different evaluation prompts")
    countries = {}
    for key, (effect, _) in l.items():
        if key[1] == "first_letter":
            countries.setdefault(key[0], []).append(effect - r[key][0])
    if len(countries) != 16 or any(len(values) != 2 for values in countries.values()):
        raise ValueError("Expected two unseen wordings for each of 16 primary countries per seed")
    return {country: mean(values) for country, values in countries.items()}


def _intervals(by_assignment):
    rng = np.random.default_rng(2881)
    seed_boot, crossed_boot, per_seed = [], [], []
    for assignment, seed_rows in sorted(by_assignment.items()):
        countries = sorted(seed_rows[0][1])
        if any(sorted(row) != countries for _, row in seed_rows):
            raise ValueError("Country sets differ within the same schedule assignment")
        matrix = np.array([[row[c] for c in countries] for _, row in seed_rows])
        per_seed.extend({"seed": seed, "assignment": assignment, "estimate_logits": float(estimate)}
                        for (seed, _), estimate in zip(seed_rows, matrix.mean(axis=1), strict=True))
        n_seeds, n_countries = matrix.shape
        row_ids = rng.integers(n_seeds, size=(10000, n_seeds))
        col_ids = rng.integers(n_countries, size=(10000, n_countries))
        seed_boot.append(matrix[row_ids].mean(axis=(1, 2)))
        crossed_boot.append(matrix[row_ids[:, :, None], col_ids[:, None, :]].mean(axis=(1, 2)))
    paired = np.array([r["estimate_logits"] for r in per_seed])
    opposite = np.array(list(product((-1, 1), repeat=len(paired))))
    point = float(paired.mean())
    return {"estimate_logits": point, "seed_ci95": np.quantile(np.mean(seed_boot, axis=0), [0.025, 0.975]).tolist(),
            "seed_and_country_ci95": np.quantile(np.mean(crossed_boot, axis=0), [0.025, 0.975]).tolist(),
            "paired_sign_flip_p_two_sided": float(np.mean(np.abs(opposite @ paired / len(paired)) >= abs(point) - 1e-12)),
            "per_seed": sorted(per_seed, key=lambda r: r["seed"])}


def analyze_primary(root, plan):
    runs = {}
    for job in plan["jobs"]:
        config, baseline, endpoint = read_run(Path(root) / job_name(job))
        if (config["seed"], config["condition"]) != (job["seed"], job["condition"]):
            raise ValueError("Run config does not match its planned seed and condition")
        runs[job["seed"], job["condition"]] = (baseline, endpoint)
    estimates = {}
    for lens in ("original", "refit"):
        for comparison in ("resampled", "control"):
            groups = {0: [], 1: []}
            for seed in plan["training_seeds"]:
                changes = _country_contrast(runs[seed, "fixed"], runs[seed, comparison], lens)
                groups[seed % 2].append((seed, changes))
            estimates[f"{lens}/fixed_minus_{comparison}"] = _intervals(groups)
    return {"primary": plan["primary"], "first_letter_practiced": estimates}
