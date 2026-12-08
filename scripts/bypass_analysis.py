"""Analyse the scrambled-J-space positive control against paired SFT, plus multi-layer ablation on base and RL.

Usage: python scripts/bypass_analysis.py <bypass-v1 dir> <core-v1 dir> [--out summary.json]
Differences are scrambled minus SFT, paired by seed; intervals are 95% bootstraps over seeds and p is a
two-sided sign-flip test over seeds.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

from core_analysis import detection_rates, stats, transplant_by_kind

GROUPS = ("dose256", "dose0")
WINDOWS = ("cue", "from_cue")
MED_LAYERS = (6, 9, 12, 15, 18, 22)


def accuracy(run):
    cond, trained = run["design"]["conditions"], run["design"]["trained"]
    acc = defaultdict(list)
    for b in run["end"]["behaviour"]:
        role = "trained" if b["city"] in trained[b["country"]] else "sibling"
        acc[f"{cond[b['country']]}/{role}"].append(float(b["prediction"] == b["gold"]))
    return {k: mean(v) for k, v in acc.items()}


def ablation(rows, conditions):
    """Net effect of ablating the country span vs a random subspace: drop in gold-letter score and in
    top-1 accuracy, per condition group and window."""
    out = {}
    for group in GROUPS:
        sel = [r for r in rows if conditions[r["country"]] == group]
        for w in WINDOWS:
            j, rnd = f"{w}/country", f"{w}/random"
            out[f"{group}/{w}/score"] = mean((r["clean"][0] - r[j][0]) - (r["clean"][0] - r[rnd][0]) for r in sel)
            out[f"{group}/{w}/accuracy"] = mean((r["clean"][1] - r[j][1]) - (r["clean"][1] - r[rnd][1]) for r in sel)
            out[f"{group}/{w}/clean_accuracy"] = mean(r["clean"][1] for r in sel)
            out[f"{group}/{w}/ablated_accuracy"] = mean(r[j][1] for r in sel)
    return out


def mediation(run):
    cond = run["design"]["conditions"]
    rows = [r for r in run["end"]["mediation"] if cond[r["country"]] == "dose256"]
    gain = mean(r["tuned"] - r["base"] for r in rows)
    out = {"gain": gain}
    for l in MED_LAYERS:
        for span in ("j", "full"):
            out[f"into_base/{span}/{l}"] = mean(r[f"into_base/{span}/{l}"] - r["base"] for r in rows) / gain
        out[f"out_of_tuned/j/{l}"] = mean(r["tuned"] - r[f"out_of_tuned/j/{l}"] for r in rows) / gain
    return out


def per_run(run, step0):
    m = {f"accuracy/{k}": v for k, v in accuracy(run).items()}
    start, _ = transplant_by_kind(step0["transplant"])
    end, _ = transplant_by_kind(run["end"]["transplant"])
    for kind in end:
        m[f"transplant_change/{kind}"] = end[kind]["push"] - start[kind]["push"]
        m[f"transplant_end/{kind}"] = end[kind]["push"]
    m.update({f"ablation/{k}": v for k, v in ablation(run["end"]["multi_ablation"], run["design"]["conditions"]).items()})
    m.update({f"mediation/{k}": v for k, v in mediation(run).items()})
    for key, v in run["end"]["probe"].items():
        m[f"probe_end/{key}"] = v
        m[f"probe_change/{key}"] = v - step0["probe"][key]
    order = run["design"]["countries"]
    rates = detection_rates([{**r, "order": order} for r in run["end"]["detect_original"]], run["design"]["conditions"])
    m["detection_cue"] = rates["cue"]["all"]
    return m


def analyze(root: Path, core_root: Path):
    rng = Random(2881)
    load = lambda p: json.loads(p.read_text())
    base = load(root / "base.json")
    seeds = sorted(int(p.stem.split("-")[-1]) for p in root.glob("scramble-*.json")
                   if (root / f"sft-{p.stem.split('-')[-1]}.json").exists())
    arms = {"sft": defaultdict(list), "scramble": defaultdict(list), "diff": defaultdict(list)}
    base_abl, rl_abl, rl_minus_sft = defaultdict(list), defaultdict(list), defaultdict(list)
    for s in seeds:
        step0 = load(core_root / f"city-main-{s:02d}.json")["step0"]
        sft, scr = load(root / f"sft-{s:02d}.json"), load(root / f"scramble-{s:02d}.json")
        ms, mc = per_run(sft, step0), per_run(scr, step0)
        for k in ms:
            arms["sft"][k].append(ms[k])
            arms["scramble"][k].append(mc.get(k, float("nan")))
            arms["diff"][k].append(mc.get(k, float("nan")) - ms[k])
        b = ablation(base["multi_ablation"], sft["design"]["conditions"])
        for k, v in b.items():
            base_abl[k].append(v)
        rl_path = root / f"rl-ablation-{s:02d}.json"
        if rl_path.exists():
            rl = load(rl_path)
            r = ablation(rl["multi_ablation"], rl["design"]["conditions"])
            for k, v in r.items():
                rl_abl[k].append(v)
                rl_minus_sft[k].append(v - ms[f"ablation/{k}"])
    summary = {
        "seeds": seeds,
        "sft": {k: mean(v) for k, v in arms["sft"].items()},
        "scramble": {k: mean(v) for k, v in arms["scramble"].items()},
        "scramble_minus_sft": {k: stats(v, rng) for k, v in arms["diff"].items()},
        "base_ablation": {k: mean(v) for k, v in base_abl.items()},
        "rl_ablation": {k: mean(v) for k, v in rl_abl.items()},
        "rl_minus_sft_ablation": {k: stats(v, rng) for k, v in rl_minus_sft.items()},
    }
    d = summary["scramble_minus_sft"]

    def below_zero(key):
        s = d.get(key, {})
        return "ci95" in s and s["ci95"][1] < 0

    summary["criteria"] = {
        "1_task_kept": all(d[f"accuracy/dose256/{r}"]["mean"] > -0.10 for r in ("trained", "sibling")),
        "2_swaps_lose_effect": below_zero("transplant_change/TT") and below_zero("transplant_change/TU"),
        "3_ablation_hurts_less": below_zero("ablation/dose256/cue/score"),
        "4_mediation_j_share_drops": below_zero("mediation/into_base/j/9") or below_zero("mediation/into_base/j/12"),
        "5_country_decodable_outside_j": summary["scramble"].get("probe_end/complement/11", 0) >= 0.5,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("core_root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = analyze(args.root, args.core_root)
    text = json.dumps(result, indent=1, default=float)
    if args.out:
        args.out.write_text(text)
    print(json.dumps(result["criteria"], indent=1))


if __name__ == "__main__":
    main()
