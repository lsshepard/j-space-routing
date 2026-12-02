"""Analyse the within-adapter dose study.

Usage: python scripts/p3_dose_analysis.py results/p3/dose/dose-llama31-v1 [--out summary.json]

Every metric is a change from step 0 to the endpoint for the same country and seed, averaged
within condition, then contrasted against the untrained (dose0) countries of the same adapter.
Intervals are 95% bootstraps over seeds; p is a two-sided paired sign-flip test over seeds.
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

METRICS = ("flip", "flip_unrelated", "flip_random", "push", "frac", "necessity", "necessity_lp",
           "patch_full", "patch_j", "readout", "accuracy", "gap")
CONSISTENT = {"dose0": 0, "dose8": 8, "dose64": 64, "dose384": 384}


def first_token(prediction):
    """Trained adapters drop the trailing period, so score the first generated token."""
    parts = str(prediction).split()
    return parts[0].strip(".") if parts else ""


def item_metrics(row):
    flips, flips_u, flips_r, pushes, fracs, gaps, pf, pj = [], [], [], [], [], [], [], []
    nec, nec_lp = [], []
    for layer in row["layers"].values():
        for k in range(2):
            g, f, ref = layer["clean"][k]
            gap = g - f
            gaps.append(gap)
            for key, store in (("concept", flips), ("unrelated", flips_u), ("random", flips_r)):
                eg, ef, _ = layer[key][k]
                store.append(float(ef > eg))
            cg, cf, cref = layer["concept"][k]
            rg, rf, rref = layer["random"][k]
            pushes.append(((cf - cref) - (f - ref)) - ((rf - rref) - (f - ref)))
            if gap > 0.5:
                fracs.append((((cf - cg) - (f - g)) - ((rf - rg) - (f - g))) / gap)
            for key, store in (("patch_full", pf), ("patch_j", pj)):
                eg, ef, _ = layer[key][k]
                store.append((ef - eg) - (f - g))
        nec.append(layer["ablate_random"][1] - layer["ablate"][1])
        nec_lp.append(layer["ablate_random"][0] - layer["ablate"][0])
    out = {"flip": mean(flips), "flip_unrelated": mean(flips_u), "flip_random": mean(flips_r),
           "push": mean(pushes), "frac": mean(fracs) if fracs else math.nan, "gap": mean(gaps),
           "necessity": mean(nec), "necessity_lp": mean(nec_lp), "patch_full": mean(pf), "patch_j": mean(pj),
           "accuracy": float(first_token(row["prediction"]) == row["expected"])}
    if "readout_rank" in row:
        out["readout"] = float(min(row["readout_rank"].values()) <= 10)
    return out


def load_run(directory: Path):
    design = json.loads((directory / "design.json").read_text())
    steps = sorted(int(p.stem.split("-")[-1]) for p in directory.glob("original-step-*.json"))
    runs = {}
    for step in steps:
        data = json.loads((directory / f"original-step-{step}.json").read_text())
        per_country = defaultdict(list)
        for row in data["rows"]:
            per_country[row["index"]].append(item_metrics(row))
        runs[step] = {"items": {i: {m: mean(v[m] for v in values if not math.isnan(v.get(m, math.nan)))
                                    if any(not math.isnan(v.get(m, math.nan)) for v in values) else math.nan
                                    for m in METRICS}
                                for i, values in per_country.items()},
                      "rows": [{"index": r["index"], "correct": first_token(r["prediction"]) == r["expected"]}
                               for r in data["rows"]],
                      "onehop": data.get("onehop"), "sibling": data.get("sibling")}
        del data
    refit = {}
    for path in directory.glob("refit-step-*.json"):
        data = json.loads(path.read_text())
        per_country = defaultdict(list)
        for row in data["rows"]:
            per_country[row["index"]].append(item_metrics(row))
        refit[data["step"]] = {i: {m: mean(v[m] for v in vs) for m in ("flip", "push")} for i, vs in per_country.items()}
    return design, runs, refit


def letter_score(entry, letter):
    letters = entry["letters"]
    k = ord(letter) - ord("A")
    others = [v for j, v in enumerate(letters) if j != k]
    return letters[k] - mean(others)


def bootstrap(values, rng, n=10000):
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(n))
    return [draws[int(0.025 * n)], draws[int(0.975 * n) - 1]]


def sign_flip(values):
    point = abs(mean(values))
    if len(values) > 16:
        rng = Random(0)
        stats = [abs(mean(v * rng.choice((-1, 1)) for v in values)) for _ in range(20000)]
    else:
        stats = [abs(mean(s * v for s, v in zip(signs, values))) for signs in product((-1, 1), repeat=len(values))]
    return mean(s >= point - 1e-12 for s in stats)


def summarize(per_seed, rng):
    values = [v for v in per_seed if not math.isnan(v)]
    if len(values) < 2:
        return {"mean": mean(values) if values else math.nan, "n_seeds": len(values)}
    return {"mean": mean(values), "ci95": bootstrap(values, rng), "p": sign_flip(values), "n_seeds": len(values),
            "positive": sum(v > 0 for v in values)}


def analyze(root: Path):
    rng = Random(2881)
    runs = {}
    for directory in sorted(root.glob("*-seed-*")):
        if (directory / "done.json").exists():
            runs[directory.name] = load_run(directory)
    out = {"runs": sorted(runs), "main": {}, "cf": {}}

    def deltas(design, run, condition, metric):
        end = max(run)
        idx = [i for i, c in enumerate(design["conditions"]) if c == condition]
        vals = [run[end]["items"][i][metric] - run[0]["items"][i][metric] for i in idx]
        vals = [v for v in vals if not math.isnan(v)]
        return mean(vals) if vals else math.nan

    def levels(design, run, condition, metric, step):
        idx = [i for i, c in enumerate(design["conditions"]) if c == condition]
        return mean(run[step]["items"][i][metric] for i in idx)

    main = {k: v for k, v in runs.items() if k.startswith("main")}
    contrasts = {"dose8-dose0": ("dose8", "dose0"), "dose64-dose0": ("dose64", "dose0"),
                 "dose384-dose0": ("dose384", "dose0"), "varied384-dose384": ("varied384", "dose384"),
                 "onehop384-dose0": ("onehop384", "dose0")}
    for metric in METRICS:
        block = {}
        for name, (a, b) in contrasts.items():
            block[name] = summarize([deltas(d, r, a, metric) - deltas(d, r, b, metric) for d, r, _ in main.values()], rng)
        slopes = []
        for design, run, _ in main.values():
            end = max(run)
            xs, ys = [], []
            for i, c in enumerate(design["conditions"]):
                if c in CONSISTENT and not math.isnan(run[end]["items"][i][metric]):
                    xs.append(math.log2(1 + CONSISTENT[c]))
                    ys.append(run[end]["items"][i][metric] - run[0]["items"][i][metric])
            if len(set(xs)) < 2:
                slopes.append(math.nan)
                continue
            mx, my = mean(xs), mean(ys)
            slopes.append(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs))
        block["slope_per_log2_dose"] = summarize(slopes, rng)
        block["levels"] = {c: {"step0": mean(levels(d, r, c, metric, 0) for d, r, _ in main.values()),
                               "end": mean(levels(d, r, c, metric, max(r)) for d, r, _ in main.values())}
                           for c in ("dose0", "dose8", "dose64", "dose384", "varied384", "onehop384")} if main else {}
        out["main"][metric] = block

    # Confidence-matched comparison: flip and push at the endpoint within bins of clean gap.
    pooled = defaultdict(list)
    for design, run, _ in main.values():
        end = max(run)
        for i, c in enumerate(design["conditions"]):
            if c in ("dose0", "dose384"):
                item = run[end]["items"][i]
                pooled[c].append((item["gap"], item["flip"], item["push"]))
    if pooled:
        gaps = sorted(g for values in pooled.values() for g, _, _ in values)
        edges = [gaps[int(len(gaps) * q)] for q in (0.25, 0.5, 0.75)]
        bins = {}
        for c, values in pooled.items():
            for g, f, p in values:
                b = sum(g > e for e in edges)
                bins.setdefault(b, {}).setdefault(c, []).append((f, p))
        out["main"]["gap_matched_endpoint"] = {
            str(b): {c: {"n": len(v), "flip": mean(x for x, _ in v), "push": mean(y for _, y in v)}
                     for c, v in conds.items()} for b, conds in sorted(bins.items())}
        out["main"]["gap_bin_edges"] = edges

    # Lens refit robustness on the primary contrast.
    refit_vals = defaultdict(list)
    for design, run, refit in main.values():
        if 0 in refit and len(refit) == 2:
            end = max(refit)
            for metric in ("flip", "push"):
                d = {c: mean(refit[end][i][metric] - refit[0][i][metric]
                             for i, cc in enumerate(design["conditions"]) if cc == c) for c in ("dose0", "dose384")}
                refit_vals[metric].append(d["dose384"] - d["dose0"])
    out["main"]["refit_dose384-dose0"] = {m: summarize(v, rng) for m, v in refit_vals.items()}

    # Sibling-city transfer for practised countries (lens-free): true-letter score change.
    sib = []
    for design, run, _ in main.values():
        end = max(run)
        change = {}
        for c in ("dose0", "dose384"):
            vals = []
            for i, cc in enumerate(design["conditions"]):
                if cc == c and first_token(run[0]["sibling"][i]["prediction"]) == design["countries"][i][0][0].upper():
                    letter = design["countries"][i][0][0].upper()
                    vals.append(letter_score(run[end]["sibling"][i], letter) - letter_score(run[0]["sibling"][i], letter))
            change[c] = mean(vals) if vals else math.nan
        sib.append(change["dose384"] - change["dose0"])
    out["main"]["sibling_true_letter_dose384-dose0"] = summarize(sib, rng)

    cf = {k: v for k, v in runs.items() if k.startswith("cf")}
    for metric in METRICS:
        out["cf"][metric] = {name: summarize([deltas(d, r, a, metric) - deltas(d, r, "dose0", metric)
                                              for d, r, _ in cf.values()], rng)
                             for name, a in (("cf64-dose0", "cf64"), ("cf384-dose0", "cf384"))}
    behaviour = defaultdict(list)
    for design, run, _ in cf.values():
        end = max(run)
        for c in ("cf64", "cf384", "dose0"):
            idx = [i for i, cc in enumerate(design["conditions"]) if cc == c]
            n_t = len(run[end]["onehop"]) // len(design["countries"])
            onehop = [run[end]["onehop"][t * len(design["countries"]) + i] for t in range(n_t) for i in idx]
            behaviour[f"{c}/onehop_true_letter"].append(
                mean(first_token(e["prediction"]) == e["country"][0].upper() for e in onehop))
            behaviour[f"{c}/twohop_expected"].append(
                mean(r["correct"] for r in run[end]["rows"] if r["index"] in idx))
            if c.startswith("cf"):
                behaviour[f"{c}/sibling_says_cf_letter"].append(
                    mean(first_token(run[end]["sibling"][i]["prediction"]) == design["cf_letters"][i] for i in idx))
                behaviour[f"{c}/sibling_cf_letter_score_change"].append(
                    mean(letter_score(run[end]["sibling"][i], design["cf_letters"][i])
                         - letter_score(run[0]["sibling"][i], design["cf_letters"][i]) for i in idx))
    out["cf"]["behaviour"] = {k: mean(v) for k, v in behaviour.items()}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = analyze(args.root)
    text = json.dumps(result, indent=1, default=float)
    if args.out:
        args.out.write_text(text + "\n")
    for metric in ("flip", "push", "readout", "necessity", "frac", "accuracy"):
        block = result["main"].get(metric, {})
        for name in ("dose384-dose0", "slope_per_log2_dose", "varied384-dose384", "onehop384-dose0"):
            s = block.get(name)
            if s and "ci95" in s:
                print(f"main {metric:10s} {name:20s} {s['mean']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] "
                      f"p={s['p']:.3f}")
    for metric in ("flip", "push", "readout", "accuracy"):
        for name, s in result["cf"].get(metric, {}).items():
            if "ci95" in s:
                print(f"cf   {metric:10s} {name:20s} {s['mean']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] p={s['p']:.3f}")
    print(json.dumps(result["cf"].get("behaviour", {}), indent=1))


if __name__ == "__main__":
    main()
