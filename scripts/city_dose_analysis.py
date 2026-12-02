"""Analyse the city dose study.

Usage: python scripts/city_dose_analysis.py <study dir> [--out summary.json]

All metrics are changes from step 0 to the endpoint, averaged per country and role (trained city or
held-out sibling), contrasted against untrained (dose0) countries in the same adapter. Intervals are
95% bootstraps over seeds; p is a two-sided paired sign-flip test over seeds.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

DOSES = {"dose0": 0, "dose16": 16, "dose64": 64, "dose256": 256}
METRICS = ("correct", "push", "shift", "flip", "flip_unrelated", "readout", "gap", "letter_score")


def row_metrics(row):
    push, shift, flip, flip_u, gap = [], [], [], [], []
    for layer in row["layers"].values():
        for k in range(2):
            g, f, ref = layer["clean"][k]
            c, u = layer["concept"][k], layer["unrelated"][k]
            push.append(((c[1] - c[2]) - (f - ref)) - ((u[1] - u[2]) - (f - ref)))
            shift.append(((c[1] - c[0]) - (f - g)) - ((u[1] - u[0]) - (f - g)))
            flip.append(float(c[1] > c[0]))
            flip_u.append(float(u[1] > u[0]))
            gap.append(g - f)
    letters = row["letters"]
    k = ord(row["gold"]) - ord("A")
    return {"correct": float(row["correct"]), "push": mean(push), "shift": mean(shift), "flip": mean(flip),
            "flip_unrelated": mean(flip_u), "gap": mean(gap),
            "readout": float(min(row["readout_rank"].values()) <= 10),
            "letter_score": letters[k] - mean(v for j, v in enumerate(letters) if j != k)}


def load(directory):
    design = json.loads((directory / "design.json").read_text())
    steps = sorted(int(p.stem.split("-")[-1]) for p in directory.glob("eval-step-*.json"))
    out = {}
    for step in (steps[0], steps[-1]):
        data = json.loads((directory / f"eval-step-{step}.json").read_text())
        cells = defaultdict(list)
        for row in data["rows"]:
            cells[(row["country"], row["role"])].append(row_metrics(row))
        out[step] = {"cells": {key: {m: mean(v[m] for v in vals) for m in METRICS} for key, vals in cells.items()},
                     "onehop": {o["country"]: float(o["prediction"] == o["gold"]) for o in data["onehop"]}}
        del data
    return design, out


def bootstrap(values, rng, n=10000):
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(n))
    return [draws[int(0.025 * n)], draws[int(0.975 * n) - 1]]


def sign_flip(values):
    point = abs(mean(values))
    stats = [abs(mean(s * v for s, v in zip(signs, values))) for signs in product((-1, 1), repeat=len(values))]
    return mean(s >= point - 1e-12 for s in stats)


def summarize(values, rng):
    values = [v for v in values if not math.isnan(v)]
    if len(values) < 2:
        return {"mean": mean(values) if values else math.nan, "n_seeds": len(values)}
    return {"mean": mean(values), "ci95": bootstrap(values, rng), "p": sign_flip(values), "n_seeds": len(values),
            "positive": sum(v > 0 for v in values)}


def analyze(root: Path):
    rng = Random(2881)
    runs = [load(d) for d in sorted(root.glob("seed-*")) if (d / "done.json").exists()]
    result = {"n_runs": len(runs), "contrasts": {}, "levels": {}, "letter_matched_sibling": {}, "onehop": {}}

    def delta(design, run, country, role, metric):
        start, end = min(run), max(run)
        return run[end]["cells"][(country, role)][metric] - run[start]["cells"][(country, role)][metric]

    for role, metric in product(("trained", "sibling"), METRICS):
        block = {}
        for dose in ("dose16", "dose64", "dose256"):
            per_seed = []
            for design, run in runs:
                cond = design["conditions"]
                a = [delta(design, run, c, role, metric) for c in design["countries"] if cond[c] == dose]
                b = [delta(design, run, c, role, metric) for c in design["countries"] if cond[c] == "dose0"]
                per_seed.append(mean(a) - mean(b))
            block[f"{dose}-dose0"] = summarize(per_seed, rng)
        slopes = []
        for design, run in runs:
            xs = [math.log2(1 + DOSES[design["conditions"][c]]) for c in design["countries"]]
            ys = [delta(design, run, c, role, metric) for c in design["countries"]]
            mx, my = mean(xs), mean(ys)
            slopes.append(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs))
        block["slope_per_log2_dose"] = summarize(slopes, rng)
        result["contrasts"][f"{role}/{metric}"] = block
        result["levels"][f"{role}/{metric}"] = {
            dose: {"start": mean(run[min(run)]["cells"][(c, role)][metric] for d, run in runs for c in d["countries"]
                                 if d["conditions"][c] == dose),
                   "end": mean(run[max(run)]["cells"][(c, role)][metric] for d, run in runs for c in d["countries"]
                               if d["conditions"][c] == dose)} for dose in DOSES}

    # Letter-matched control: siblings of untrained countries whose answer letter was trained in this adapter.
    for metric in ("correct", "letter_score"):
        per_seed = []
        for design, run in runs:
            cond = design["conditions"]
            trained_letters = {c[1].upper() for c in design["countries"] if cond[c] == "dose256"}
            treated = [delta(design, run, c, "sibling", metric) for c in design["countries"] if cond[c] == "dose256"]
            control = [delta(design, run, c, "sibling", metric) for c in design["countries"]
                       if cond[c] == "dose0" and c[1].upper() in trained_letters]
            per_seed.append(mean(treated) - mean(control) if control else math.nan)
        result["letter_matched_sibling"][metric] = summarize(per_seed, rng)

    for dose in DOSES:
        result["onehop"][dose] = {
            "start": mean(run[min(run)]["onehop"][c] for d, run in runs for c in d["countries"] if d["conditions"][c] == dose),
            "end": mean(run[max(run)]["onehop"][c] for d, run in runs for c in d["countries"] if d["conditions"][c] == dose)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = analyze(args.root)
    if args.out:
        args.out.write_text(json.dumps(result, indent=1, default=float))
    for key, block in result["contrasts"].items():
        s = block["dose256-dose0"]
        if "ci95" in s:
            print(f"{key:24s} dose256-dose0 {s['mean']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] p={s['p']:.3f}")


if __name__ == "__main__":
    main()
