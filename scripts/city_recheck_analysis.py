"""Analyse the city dose re-check (post hoc, exploratory).

Usage: python scripts/city_recheck_analysis.py <recheck dir> [--out summary.json]

Swap metrics use the city study's definitions (push = concept swap minus unrelated swap on the foil
letter relative to the other wrong letters; shift is relative to the gold letter), computed separately
for untrained-country and trained-country partners on the same adapter. Contrasts are endpoint minus
step 0, dose minus dose0 within adapter; 95% bootstrap over seeds, two-sided paired sign-flip p.
Readout: hit = best rank <= 10 over city tokens and layers, for the own country and a random other one,
in the task prompts and in task-irrelevant prompts.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

from city_dose_analysis import DOSES, row_metrics, summarize

SETS = ("untrained_partners", "trained_partners")
SWAP_METRICS = ("push", "shift", "flip", "flip_unrelated", "gap")


def hit(ranks):
    return float(min(ranks.values()) <= 10)


def metrics(row):
    out = {"correct": float(row["correct"]), "readout_own": hit(row["readout_rank"]),
           "readout_other": hit(row["readout_other_rank"])}
    for name in SETS:
        m = row_metrics({"layers": row["swaps"][name], "letters": row["letters"], "gold": row["gold"],
                         "correct": row["correct"], "readout_rank": row["readout_rank"]})
        out.update({f"{name}/{k}": m[k] for k in SWAP_METRICS})
    return out


def load(directory):
    design = json.loads((directory / "design.json").read_text())
    steps = sorted(int(p.stem.split("-")[-1]) for p in directory.glob("eval-step-*.json"))
    out = {}
    for step in (steps[0], steps[-1]):
        data = json.loads((directory / f"eval-step-{step}.json").read_text())
        cells = defaultdict(list)
        for row in data["rows"]:
            cells[(row["country"], row["role"])].append(metrics(row))
        irr = defaultdict(list)
        for r in data["irrelevant"]:
            irr[(r["country"], r["role"])].append({"irrelevant_own": hit(r["ranks"]["own"]),
                                                   "irrelevant_other": hit(r["ranks"]["other"])})
        merged = {}
        for key, vals in cells.items():
            merged[key] = {m: mean(v[m] for v in vals) for m in vals[0]}
            merged[key].update({m: mean(v[m] for v in irr[key]) for m in ("irrelevant_own", "irrelevant_other")})
        out[step] = merged
        del data
    return design, out


def analyze(root: Path):
    rng = Random(2881)
    runs = [load(d) for d in sorted(Path(root).glob("seed-*")) if (d / "done.json").exists()]
    names = list(next(iter(runs[0][1][min(runs[0][1])].values())).keys())
    result = {"n_runs": len(runs), "contrasts": {}, "levels": {}}

    def delta(run, country, role, m):
        return run[max(run)][(country, role)][m] - run[min(run)][(country, role)][m]

    for role in ("trained", "sibling"):
        for m in names:
            block = {}
            for dose in ("dose16", "dose64", "dose256"):
                per_seed = []
                for design, run in runs:
                    cond = design["conditions"]
                    a = [delta(run, c, role, m) for c in design["countries"] if cond[c] == dose]
                    b = [delta(run, c, role, m) for c in design["countries"] if cond[c] == "dose0"]
                    a, b = [x for x in a if not math.isnan(x)], [x for x in b if not math.isnan(x)]
                    per_seed.append(mean(a) - mean(b) if a and b else math.nan)
                block[f"{dose}-dose0"] = summarize(per_seed, rng)
            slopes = []
            for design, run in runs:
                pts = [(math.log2(1 + DOSES[design["conditions"][c]]), delta(run, c, role, m))
                       for c in design["countries"]]
                pts = [(x, y) for x, y in pts if not math.isnan(y)]
                mx, my = mean(x for x, _ in pts), mean(y for _, y in pts)
                slopes.append(sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts))
            block["slope_per_log2_dose"] = summarize(slopes, rng)
            result["contrasts"][f"{role}/{m}"] = block
            result["levels"][f"{role}/{m}"] = {
                dose: {when: mean(v for d, run in runs for c in d["countries"] if d["conditions"][c] == dose
                                  for v in [run[pick(run)][(c, role)][m]] if not math.isnan(v))
                       for when, pick in (("start", min), ("end", max))}
                for dose in DOSES}
    # Trained minus untrained partners, endpoint change, per dose (does the swap reach the learned letters?).
    for role in ("trained", "sibling"):
        block = {}
        for dose in DOSES:
            per_seed = []
            for design, run in runs:
                cs = [c for c in design["countries"] if design["conditions"][c] == dose]
                per_seed.append(mean(delta(run, c, role, "trained_partners/push")
                                     - delta(run, c, role, "untrained_partners/push") for c in cs))
            block[dose] = summarize(per_seed, rng)
        result["contrasts"][f"{role}/push_trained_minus_untrained_partners"] = block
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
        s = block.get("dose256-dose0") or block.get("dose256")
        if s and "ci95" in s:
            print(f"{key:48s} dose256 {s['mean']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] p={s['p']:.3f}")


if __name__ == "__main__":
    main()
