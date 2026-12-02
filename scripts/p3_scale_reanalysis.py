"""Re-score the P3 geography primary endpoint with logit-scale-free metrics.

The preregistered primary metric is a shift in the raw foil-minus-gold logit gap.
Training inflates the clean gold logit (about 25 -> 41) and the clean gap (about 9 -> 22-24),
so raw-logit shifts grow even if the swap moves the answer by the same relative amount.
This script recomputes the primary contrast (practiced first-letter questions, original
J-lens, step 0 -> 600, repeated minus varied) under four metrics:

- raw:       the preregistered net shift (concept minus random), in logits
- frac:      net shift divided by the clean correct-vs-foil gap (items with gap > 0.5)
- flip:      share of (wording, foil, layer) cells where the swap makes the foil beat gold;
             invariant to any positive rescaling of the logits
- gap:       the clean correct-vs-foil gap itself, in logits

Inputs are the per-layer scores in `foil_layers`, which exist for practiced
first-letter questions at steps 0 and 600 only.

Usage: python scripts/p3_scale_reanalysis.py [--out results/p3/geography_scale_reanalysis.json]
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

RECORDS = Path("results/p3/geography_study_evaluations.jsonl.gz")
METRICS = ("raw", "frac", "flip", "gap")
MIN_GAP = 0.5


def load(path):
    cells = defaultdict(lambda: defaultdict(list))
    with gzip.open(path, "rt") as f:
        for line in f:
            row = json.loads(line)
            if "foil_layers" not in row or row["mode"] != "original":
                continue
            layers = row["foil_layers"]
            if isinstance(layers, str):
                layers = ast.literal_eval(layers)
            key = (row["condition"], row["seed"], row["question"].split("/")[1], row["step"])
            for foil in layers:
                for scores in foil.values():
                    clean, concept, random = scores["clean"], scores["concept"], scores["random"]
                    gap = clean[0] - clean[1]
                    raw = (concept[1] - concept[0]) - (random[1] - random[0])
                    cell = cells[key]
                    cell["raw"].append(raw)
                    cell["flip"].append(float(concept[1] > concept[0]))
                    cell["gap"].append(gap)
                    if gap > MIN_GAP:
                        cell["frac"].append(raw / gap)
    return cells


def change(cells, condition, seed, country, metric):
    return mean(cells[(condition, seed, country, 600)][metric]) - mean(cells[(condition, seed, country, 0)][metric])


def bootstrap(values, rng, n=10000):
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(n))
    return [draws[int(0.025 * n)], draws[int(0.975 * n) - 1]]


def sign_flip_p(values):
    point = abs(mean(values))
    stats = [abs(mean(s * v for s, v in zip(signs, values))) for signs in product((-1, 1), repeat=len(values))]
    return mean(s >= point - 1e-12 for s in stats)


def analyze(cells):
    seeds = sorted({key[1] for key in cells})
    rng = Random(2881)
    result = {}
    for metric in METRICS:
        per_seed, arms = [], {"fixed": [], "resampled": []}
        by_assignment = defaultdict(lambda: defaultdict(list))
        for seed in seeds:
            countries = sorted({key[2] for key in cells if key[1] == seed})
            for arm in arms:
                values = [change(cells, arm, seed, c, metric) for c in countries]
                arms[arm].append(mean(values))
                by_assignment[seed % 2][arm].extend(values)
            per_seed.append(arms["fixed"][-1] - arms["resampled"][-1])
        result[metric] = {
            "repeated_change": {"mean": mean(arms["fixed"]), "seed_ci95": bootstrap(arms["fixed"], rng)},
            "varied_change": {"mean": mean(arms["resampled"]), "seed_ci95": bootstrap(arms["resampled"], rng)},
            "repeated_minus_varied": {"mean": mean(per_seed), "seed_ci95": bootstrap(per_seed, rng),
                                      "paired_sign_flip_p_two_sided": sign_flip_p(per_seed),
                                      "seeds_positive": sum(v > 0 for v in per_seed)},
            "per_seed_repeated_minus_varied": dict(zip(seeds, per_seed)),
            "by_assignment": {a: {arm: mean(v) for arm, v in arms_.items()} for a, arms_ in sorted(by_assignment.items())},
        }
    levels = {}
    for condition, step in product(("fixed", "resampled", "control"), (0, 600)):
        keys = [k for k in cells if k[0] == condition and k[3] == step]
        levels[f"{condition}/{step}"] = {m: mean(v for k in keys for v in cells[k][m]) for m in METRICS}
    return {"source": str(RECORDS), "scope": "practiced first_letter, original J-lens, layers 5-14, both wordings and foils",
            "min_gap_for_frac": MIN_GAP, "contrasts": result, "levels": levels}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--out", type=Path, default=Path("results/p3/geography_scale_reanalysis.json"))
    args = parser.parse_args()
    result = analyze(load(args.records))
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    for metric, r in result["contrasts"].items():
        d = r["repeated_minus_varied"]
        print(f"{metric:5s} repeated {r['repeated_change']['mean']:+.3f}  varied {r['varied_change']['mean']:+.3f}  "
              f"diff {d['mean']:+.3f} {[round(x, 3) for x in d['seed_ci95']]}  p={d['paired_sign_flip_p_two_sided']:.3f}")


if __name__ == "__main__":
    main()
