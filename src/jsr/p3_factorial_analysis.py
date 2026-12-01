"""Analyze paired variety runs and within-model repetition assignments."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from jsr.p3_analyze import changes, read_run
from jsr.p3_followup import CONDITIONS, LABELS
from jsr.p3_study import job_name


def country_changes(baseline, endpoint, lens, test):
    by_country = defaultdict(list)
    for (country, operation, _), effect_and_accuracy in changes(baseline, endpoint, lens, test).items():
        if operation == "first_letter":
            by_country[country].append(effect_and_accuracy)
    if any(len(rows) != 2 for rows in by_country.values()):
        raise ValueError("Expected two evaluation wordings per country")
    return {country: (mean(row[0] for row in pairs), mean(row[1] for row in pairs))
            for country, pairs in by_country.items()}


def components(values, high):
    """Country-level contributions to three balanced factorial contrasts."""
    low_variety, high_variety = values[:, 0, :], values[:, 1, :]
    polarity = np.where(high, 1, -1)
    return {"repetition": (low_variety + high_variety) * polarity,
            "variety": high_variety - low_variety,
            "interaction": 2 * (high_variety - low_variety) * polarity}


def intervals(matrix, seed_draws, country_draws):
    seed_only = matrix[seed_draws].mean(axis=(1, 2))
    crossed = matrix[seed_draws[:, :, None], country_draws[:, None, :]].mean(axis=(1, 2))
    return {"logits": float(matrix.mean()), "seed_only_ci95": np.quantile(seed_only, [0.025, 0.975]).tolist(),
            "seed_and_country_ci95": np.quantile(crossed, [0.025, 0.975]).tolist(),
            "familywise_ci95": np.quantile(crossed, [0.05 / 6, 1 - 0.05 / 6]).tolist(),
            "per_seed_logits": matrix.mean(axis=1).tolist()}


def analyze_factorial(root, plan):
    seeds = plan["training_seeds"]
    countries = [p["country"] for p in plan["manifest"][0]["fixed"]]
    if len(countries) != 32 or len(set(countries)) != 32 or list(CONDITIONS) != plan["conditions"]:
        raise ValueError("Unexpected factorial training design")
    jobs = {(job["seed"], job["condition"]): job for job in plan["jobs"]}
    assignment = np.asarray([jobs[seed, CONDITIONS[0]]["assignment"] for seed in seeds])
    country_groups = np.arange(len(countries)) % 4
    high = ((assignment[:, None] ^ country_groups) & 1).astype(bool)
    results = {"primary": plan["primary"], "training_seeds": seeds, "lenses": {}}

    rng = np.random.default_rng(8347)
    seed_draws = np.concatenate([rng.choice(xs, (12000, len(xs))) for group in range(4)
                                 for xs in [np.flatnonzero(assignment == group)]], axis=1)
    # Reuse the same country draw across seed assignments. Every capital recurs under each treatment.
    country_draws = np.concatenate([rng.choice(xs, (12000, len(xs))) for group in range(4)
                                    for xs in [np.flatnonzero(country_groups == group)]], axis=1)
    lenses = ("original", "refit", "fixed_norm")
    storage = {lens: np.zeros((len(seeds), len(CONDITIONS), len(countries), 2)) for lens in lenses}
    for seed_index, seed in enumerate(seeds):
        for cond_index, condition in enumerate(CONDITIONS):
            job = jobs[seed, condition]
            config, baseline, endpoint = read_run(Path(root) / job_name(job))
            if (config["seed"], config["condition"], job["assignment"]) != (seed, condition, assignment[seed_index]):
                raise ValueError("Run does not match its paired schedule assignment")
            baseline["fixed_norm"] = baseline["original"]
            for lens in lenses:
                by_country = country_changes(baseline, endpoint, lens, "practiced")
                if set(by_country) != set(countries):
                    raise ValueError("Missing factorial target countries")
                storage[lens][seed_index, cond_index] = [by_country[code] for code in countries]

    for lens in lenses:
        net, accuracy = storage[lens][..., 0], storage[lens][..., 1]
        contrasts = {name: intervals(matrix, seed_draws, country_draws) for name, matrix in components(net, high).items()}
        results["lenses"][lens] = {
            "contrasts": contrasts,
            "net_change_by_cell": {condition: {label: float(net[:, i][high == bool(d)].mean())
                                               for d, label in enumerate(LABELS)} for i, condition in enumerate(CONDITIONS)},
            "accuracy_change_by_cell": {condition: {label: float(accuracy[:, i][high == bool(d)].mean())
                                                    for d, label in enumerate(LABELS)}
                                        for i, condition in enumerate(CONDITIONS)},
        }
    return results
