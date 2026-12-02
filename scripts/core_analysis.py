"""Analyse the core follow-up package (transplant swaps, monitor detection, mediation, probes).

Usage: python scripts/core_analysis.py <core-v1 dir> [--out summary.json]
Intervals are 95% bootstraps over seeds; p is a two-sided sign-flip test over seeds.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

WINDOWS = ("cue", "after_cue", "final")


def stats(values, rng):
    values = [v for v in values if v == v]
    if len(values) < 2:
        return {"mean": mean(values) if values else None, "n": len(values)}
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10000))
    point = abs(mean(values))
    flips = [abs(mean(s * v for s, v in zip(signs, values))) for signs in product((-1, 1), repeat=len(values))]
    return {"mean": mean(values), "ci95": [draws[250], draws[9749]], "p": mean(f >= point - 1e-12 for f in flips),
            "n": len(values), "positive": sum(v > 0 for v in values)}


def transplant_by_kind(rows):
    """Mean foil-push (concept minus unrelated) and flip rate per pair kind, over layers."""
    out = defaultdict(lambda: defaultdict(list))
    per_layer = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for k, kind in enumerate(row["pair_kinds"]):
            pushes, flips = [], []
            for layer, values in row["layers"].items():
                g, f, ref = values["clean"][k]
                c, u = values["concept"][k], values["unrelated"][k]
                push = ((c[1] - c[2]) - (f - ref)) - ((u[1] - u[2]) - (f - ref))
                pushes.append(push)
                flips.append(float(c[1] > c[0]))
                per_layer[kind][int(layer)].append(push)
            out[kind]["push"].append(mean(pushes))
            out[kind]["flip"].append(mean(flips))
    return ({kind: {m: mean(v) for m, v in metrics.items()} for kind, metrics in out.items()},
            {kind: {l: mean(v) for l, v in sorted(layers.items())} for kind, layers in per_layer.items()})


def detection_rates(records, conditions=None):
    """Detection rate at a 1% false-positive threshold pooled over prompts, per window; by condition."""
    out = {}
    for window in WINDOWS:
        countries = None
        own, null = [], []
        for rec in records:
            scores = rec["scores"][window]
            own.append((rec["country"], scores))
            null.extend(scores)
        # Null: scores of countries not in the prompt. Own score is removed per prompt below.
        null = []
        hits = []
        order = None
        for rec in records:
            scores = rec["scores"][window]
            if order is None:
                order = rec["order"]
            i = order.index(rec["country"])
            null.extend(s for j, s in enumerate(scores) if j != i)
        threshold = sorted(null)[int(0.99 * len(null))]
        by = defaultdict(list)
        for rec in records:
            i = order.index(rec["country"])
            hit = float(rec["scores"][window][i] > threshold)
            by["all"].append(hit)
            if conditions:
                by[conditions[rec["country"]]].append(hit)
        out[window] = {k: mean(v) for k, v in by.items()}
    return out


def analyze(root: Path):
    rng = Random(2881)
    jobs = {p.stem: json.loads(p.read_text()) for p in sorted(root.glob("*.json")) if p.stem != "summary"}
    result = {"jobs": sorted(jobs)}

    # ---- City: transplant, detection, mediation, probes, behaviour ----
    for arm in ("main", "control", "rl"):
        runs = [v for k, v in jobs.items() if k.startswith(f"city-{arm}-")]
        if not runs:
            continue
        block = {"n_seeds": len(runs)}
        deltas = defaultdict(list)
        end_levels = defaultdict(list)
        layer_profiles = defaultdict(lambda: defaultdict(list))
        for run in runs:
            start, _ = transplant_by_kind(run["step0"]["transplant"])
            end, layers = transplant_by_kind(run["end"]["transplant"])
            for kind in end:
                for m in ("push", "flip"):
                    deltas[f"{kind}/{m}"].append(end[kind][m] - start[kind][m])
                    end_levels[f"{kind}/{m}"].append(end[kind][m])
                for l, v in layers[kind].items():
                    layer_profiles[kind][l].append(v)
        block["transplant_change"] = {k: stats(v, rng) for k, v in deltas.items()}
        block["transplant_vs_UU"] = {f"{kind}-UU/{m}": stats([a - b for a, b in zip(deltas[f"{kind}/{m}"], deltas[f"UU/{m}"])], rng)
                                     for kind in ("TT", "TU", "UT") for m in ("push", "flip")}
        block["transplant_end_levels"] = {k: mean(v) for k, v in end_levels.items()}
        block["transplant_end_by_layer"] = {kind: {l: mean(v) for l, v in sorted(ls.items())} for kind, ls in layer_profiles.items()}

        for lens in ("original", "refit"):
            per = defaultdict(list)
            for run in runs:
                cond = run["design"]["conditions"]
                order = run["design"]["countries"]
                for step in ("step0", "end"):
                    recs = [{**r, "order": order} for r in run[step][f"detect_{lens}"]]
                    rates = detection_rates(recs, cond)
                    for w, r in rates.items():
                        for c, v in r.items():
                            per[f"{step}/{w}/{c}"].append(v)
                for w in WINDOWS:
                    per[f"change_256_minus_0/{w}"].append(
                        (per[f"end/{w}/dose256"][-1] - per[f"step0/{w}/dose256"][-1])
                        - (per[f"end/{w}/dose0"][-1] - per[f"step0/{w}/dose0"][-1]))
            block[f"detection_{lens}"] = {k: (stats(v, rng) if k.startswith("change") else mean(v)) for k, v in per.items()}

        med = defaultdict(list)
        for run in runs:
            cond = run["design"]["conditions"]
            rows = [r for r in run["end"]["mediation"] if cond[r["country"]] == "dose256"]
            gain = mean(r["tuned"] - r["base"] for r in rows)
            med["gain"].append(gain)
            for key in rows[0]:
                if key.startswith("into_base/"):
                    med[key].append(mean(r[key] - r["base"] for r in rows) / gain)
                elif key.startswith("out_of_tuned/"):
                    med[key].append(mean(r["tuned"] - r[key] for r in rows) / gain)
        block["mediation_share_of_gain"] = {k: stats(v, rng) for k, v in med.items()}

        probes = defaultdict(list)
        for run in runs:
            for key, v in run["end"]["probe"].items():
                probes[f"end/{key}"].append(v)
                probes[f"change/{key}"].append(v - run["step0"]["probe"][key])
        block["probe"] = {k: (stats(v, rng) if k.startswith("change") else mean(v)) for k, v in probes.items()}

        acc = defaultdict(list)
        for run in runs:
            cond = run["design"]["conditions"]
            trained = run["design"]["trained"]
            per = defaultdict(list)
            for b in run["end"]["behaviour"]:
                role = "trained" if b["city"] in trained[b["country"]] else "sibling"
                per[f"{cond[b['country']]}/{role}"].append(float(b["prediction"] == b["gold"]))
            for k, v in per.items():
                acc[k].append(mean(v))
        block["end_accuracy"] = {k: mean(v) for k, v in sorted(acc.items())}
        result[f"city_{arm}"] = block

    # ---- RL minus supervised, paired by seed ----
    pairs = [(jobs[f"city-rl-{s:02d}"], jobs[f"city-main-{s:02d}"]) for s in range(8)
             if f"city-rl-{s:02d}" in jobs and f"city-main-{s:02d}" in jobs]
    if pairs:
        diff = defaultdict(list)
        for rl, sft in pairs:
            for name, run in (("rl", rl), ("sft", sft)):
                cond = run["design"]["conditions"]
                trained = run["design"]["trained"]
                acc = defaultdict(list)
                for b in run["end"]["behaviour"]:
                    role = "trained" if b["city"] in trained[b["country"]] else "sibling"
                    acc[f"{cond[b['country']]}/{role}"].append(float(b["prediction"] == b["gold"]))
                run["_acc"] = {k: mean(v) for k, v in acc.items()}
                rows = [r for r in run["end"]["mediation"] if cond[r["country"]] == "dose256"]
                gain = mean(r["tuned"] - r["base"] for r in rows)
                run["_med"] = {k: mean(r[k] - r["base"] for r in rows) / gain for k in rows[0] if k.startswith("into_base/")}
                start, _ = transplant_by_kind(run["step0"]["transplant"])
                end, _ = transplant_by_kind(run["end"]["transplant"])
                run["_tp"] = {f"{k}/push": end[k]["push"] - start[k]["push"] for k in end}
            for key in rl["_acc"]:
                diff[f"accuracy/{key}"].append(rl["_acc"][key] - sft["_acc"][key])
            transfer = lambda r: r["_acc"]["dose256/sibling"] / max(r["_acc"]["dose256/trained"], 1e-6)
            diff["transfer_ratio_256"].append(transfer(rl) - transfer(sft))
            for key in rl["_med"]:
                diff[f"mediation/{key}"].append(rl["_med"][key] - sft["_med"][key])
            for key in rl["_tp"]:
                diff[f"transplant_change/{key}"].append(rl["_tp"][key] - sft["_tp"].get(key, float("nan")))
        result["rl_minus_sft"] = {k: stats(v, rng) for k, v in diff.items()}

    # ---- Capitals: detection only ----
    runs = [v for k, v in jobs.items() if k.startswith("capital-")]
    if runs:
        block = {"n_seeds": len(runs)}
        for lens in ("original", "refit"):
            per = defaultdict(list)
            for run in runs:
                cond = run["conditions"]
                order = list(cond)
                for step in ("step0", "end"):
                    rates = detection_rates([{**r, "order": order} for r in run[step][f"detect_{lens}"]], cond)
                    for w, r in rates.items():
                        for c, v in r.items():
                            per[f"{step}/{w}/{c}"].append(v)
                for w in WINDOWS:
                    per[f"change_384_minus_0/{w}"].append(
                        (per[f"end/{w}/dose384"][-1] - per[f"step0/{w}/dose384"][-1])
                        - (per[f"end/{w}/dose0"][-1] - per[f"step0/{w}/dose0"][-1]))
            block[f"detection_{lens}"] = {k: (stats(v, rng) if k.startswith("change") else mean(v)) for k, v in per.items()}
        result["capitals"] = block

    if "rescan" in jobs:
        per = defaultdict(list)
        for row in jobs["rescan"]["rows"]:
            for layer, values in row["layers"].items():
                for k in range(2):
                    g, f, ref = values["clean"][k]
                    c, u = values["concept"][k], values["unrelated"][k]
                    per[int(layer)].append(((c[1] - c[2]) - (f - ref)) - ((u[1] - u[2]) - (f - ref)))
        result["rescan_push_by_layer"] = {l: mean(v) for l, v in sorted(per.items())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = analyze(args.root)
    text = json.dumps(result, indent=1, default=float)
    if args.out:
        args.out.write_text(text)
    print(text[:6000])


if __name__ == "__main__":
    main()
