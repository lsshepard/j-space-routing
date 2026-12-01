"""Compute paired P3 endpoint contrasts from finished checkpoint evaluations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean

from jsr.p3 import item_effect


def read_run(directory):
    run = Path(directory)
    config = json.loads((run / "config.json").read_text())
    steps = {p: json.loads((run / "causal_eval" / f"step-{p}.json").read_text())
             for p in (0, config["steps"])}
    return config, steps[0], steps[config["steps"]]


def item_key(row):
    return row["entity"], row.get("operation", row.get("multiplier")), row["prompt"]


def changes(initial, final, lens, test):
    before = {item_key(r): r for r in initial[lens][test]["records"]}
    after = {item_key(r): r for r in final[lens][test]["records"]}
    if before.keys() != after.keys():
        raise ValueError("Different test items across checkpoints")

    def net(row):
        return item_effect(row, "concept") - item_effect(row, "random")

    return {k: (net(r) - net(before[k]), int(r["correct"]) - int(before[k]["correct"]))
            for k, r in after.items()}


def contrast(left, right, *, seed, lens, test, operation=None):
    l = changes(*left, lens, test)
    r = changes(*right, lens, test)
    if l.keys() != r.keys():
        raise ValueError("Paired conditions must use the same test prompts")
    if operation is not None:
        l = {k: v for k, v in l.items() if k[1] == operation}
        r = {k: v for k, v in r.items() if k[1] == operation}
    by_entity = {}
    for key in l:
        by_entity.setdefault(key[0], []).append(l[key][0] - r[key][0])
    blocks = [mean(x) for x in by_entity.values()]
    rng = Random(seed)
    boot = sorted(mean(rng.choices(blocks, k=len(blocks))) for _ in range(4000))
    key = "countries" if "countries" in left[0][lens][test]["summary"] else "operand_pairs"
    return {"contrast_logits": mean(blocks), key: len(blocks),
            "conditional_item_ci95": [boot[100], boot[3899]],
            "left_accuracy_change": mean(x[1] for x in l.values()),
            "right_accuracy_change": mean(x[1] for x in r.values())}


def analyze(runs):
    paired = {}
    for run in runs:
        cfg, baseline, final = read_run(run)
        key = (cfg["family"], cfg["seed"], cfg["split_seed"])
        group = paired.setdefault(key, {})
        if cfg["condition"] in group:
            raise ValueError(f"Duplicate condition {cfg['condition']} for {key}")
        group[cfg["condition"]] = (baseline, final)
    result = []
    if len({key[0] for key in paired}) != 1:
        raise ValueError("Analyze one task family at a time")
    for (family, seed, split_seed), group in sorted(paired.items()):
        if set(group) != {"fixed", "resampled", "control"}:
            raise ValueError(f"Need three matched conditions for seed {seed}, split {split_seed}")
        row = {"family": family, "training_seed": seed, "split_seed": split_seed, "contrasts": {}}
        for lens in ("original", "refit"):
            lens_presence = [lens in stage for run in group.values() for stage in run]
            if not any(lens_presence):
                continue
            if not all(lens_presence):
                raise ValueError(f"Missing {lens} results in a paired run")
            for test in group["fixed"][0][lens]:
                comparisons = (("fixed_minus_varied", "fixed", "resampled"),
                               ("fixed_minus_control", "fixed", "control"))
                records = group["fixed"][0][lens][test]["records"]
                operations = sorted({r["operation"] for r in records}) if family == "geography" else []
                for operation in (None, *operations):
                    label = f"{lens}/{test}" if operation is None else f"{lens}/{test}/{operation}"
                    row["contrasts"][label] = {
                        name: contrast(group[a], group[b], seed=seed, lens=lens, test=test, operation=operation)
                        for name, a, b in comparisons}
        result.append(row)
    primary = [r["contrasts"]["original/practiced"]["fixed_minus_varied"]["contrast_logits"] for r in result]
    return {"primary_mean_logits": mean(primary), "primary_seed_range_logits": [min(primary), max(primary)],
            "paired_seeds": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(analyze(args.runs), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
