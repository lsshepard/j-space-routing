"""Pre-registered analysis for the Phase 1 pilot (docs/phase1_preregistration.md).

Usage: python -m jspace.analyze_p1 results/p1/llama3.1-8b-it.jsonl [--out report.md]
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict

PRIMARY_T = {"F1": ["T"], "F2": ["T_latent", "T_instr"]}
SCORED_FOR_CORRECTNESS = {"F1": ["N", "R", "T"], "F2": ["N", "R", "T_latent", "T_instr"]}
N_BOOT = 10000


def mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def boot_ci(vals, n=N_BOOT, seed=0):
    vals = [v for v in vals if v is not None and not math.isnan(v)]
    if len(vals) < 3:
        return (float("nan"), float("nan"), float("nan"))
    rng = random.Random(seed)
    ms = sorted(mean([vals[rng.randrange(len(vals))] for _ in vals]) for _ in range(n))
    return mean(vals), ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def boot_p_two_sided(vals, n=N_BOOT, seed=1):
    """Bootstrap p-value for mean != 0 (percentile-inversion)."""
    vals = [v for v in vals if v is not None and not math.isnan(v)]
    if len(vals) < 3:
        return float("nan")
    rng = random.Random(seed)
    ms = [mean([vals[rng.randrange(len(vals))] for _ in vals]) for _ in range(n)]
    lo = sum(m <= 0 for m in ms) / n
    hi = sum(m >= 0 for m in ms) / n
    return min(1.0, 2 * min(lo, hi))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def fmt(t):
    m, lo, hi = t
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.jsonl)]
    model = args.jsonl.split("/")[-1].replace(".jsonl", "")
    out = [f"# Phase 1 pilot analysis: {model}\n",
           "All effects are drops in log-probability of the clean correct answer (nats), "
           "averaged over swap partners; positive = intervention hurts. "
           "Brackets: 95% bootstrap CI over units (item x concept).\n"]

    # ---- behaviour
    acc = defaultdict(list)
    for r in recs:
        acc[(r["family"], r["arm"])].append(r["correct"])
    out.append("## Behaviour (top-1 accuracy)\n\n| family | arm | n | acc |\n|---|---|---|---|")
    for k in sorted(acc):
        out.append(f"| {k[0]} | {k[1]} | {len(acc[k])} | {mean(acc[k]):.2f} |")
    letter_ok = mean(acc.get(("F2", "T_letter"), [0])) >= 0.80
    out.append(f"\nT_letter inclusion rule (acc >= 0.80): **{'included' if letter_ok else 'excluded'}**.\n")

    # ---- units
    units = defaultdict(dict)  # (family, item, X) -> arm -> record
    for r in recs:
        units[(r["family"], r["item"], r["X"])][r["arm"]] = r

    def unit_correct(fam, u):
        return all(u.get(a, {}).get("correct", False) for a in SCORED_FOR_CORRECTNESS[fam])

    def eff(r, key, field="drop"):
        vals = [s[key][field] for s in r.get("swaps", []) if key in s and field in s[key]]
        return mean(vals) if vals else float("nan")

    def arm_eff(u, fam, arm_group, key, field="drop"):
        arms = PRIMARY_T[fam] if arm_group == "T" else [arm_group]
        vals = [eff(u[a], key, field) for a in arms if a in u]
        return mean(vals) if vals else float("nan")

    primary_tests = []
    for subset in ("all", "correct"):
        out.append(f"\n## Swap effects ({'all units' if subset == 'all' else 'units correct in all scored arms'})\n")
        for fam in ("F1", "F2"):
            us = [u for (f, _, _), u in units.items() if f == fam and (subset == "all" or unit_correct(f, u))]
            if not us:
                continue
            arms = ["N", "A", "R", "T"] if fam == "F1" else ["N", "R", "T"]
            out.append(f"\n### {fam} (n units = {len(us)})\n")
            out.append("| position | method | " + " | ".join(arms) + " |")
            out.append("|---|---|" + "---|" * len(arms))
            for pos in ("cue", "final"):
                for m in ("jlens", "jpp", "rlens", "logit", "random", "answer"):
                    row = []
                    for a in arms:
                        vals = [arm_eff(u, fam, a, f"{pos}:{m}") for u in us]
                        row.append(fmt(boot_ci(vals)) if not math.isnan(mean(vals)) else "—")
                    out.append(f"| {pos} | {m} | " + " | ".join(row) + " |")
            # contrasts (primary: jlens)
            out.append("\nContrasts (J-lens X-swap):\n")
            for pos in ("cue", "final"):
                key = f"{pos}:jlens"
                cons = [("T-N", "T", "N"), ("R-N", "R", "N"), ("T-R", "T", "R")]
                if fam == "F1":
                    cons.append(("A-R", "A", "R"))
                for name, a1, a2 in cons:
                    d = [arm_eff(u, fam, a1, key) - arm_eff(u, fam, a2, key) for u in us]
                    ci = boot_ci(d)
                    p = boot_p_two_sided(d)
                    out.append(f"- {pos} {name}: {fmt(ci)} (bootstrap p={p:.4f})")
                    if subset == "all" and name == "T-N":
                        primary_tests.append((f"{fam} {pos} T-N", p, ci))
                    if subset == "all" and name == "R-N":
                        primary_tests.append((f"{fam} {pos} R-N (support criterion)", p, ci))
                # X-swap vs answer-swap in T arms
                d = [arm_eff(u, fam, "T", key) - arm_eff(u, fam, "T", f"{pos}:answer") for u in us]
                out.append(f"- {pos} T arm, X-swap minus answer-swap: {fmt(boot_ci(d))}")
            # shift / flip (R and T)
            for a in ("R", "T"):
                for pos in ("cue", "final"):
                    sh = [arm_eff(u, fam, a, f"{pos}:jlens", "shift") for u in us]
                    fl = [arm_eff(u, fam, a, f"{pos}:jlens", "flip") for u in us]
                    out.append(f"- {a} {pos} J-lens swap: logit-diff shift toward partner {fmt(boot_ci(sh))}, "
                               f"flip rate {mean(fl):.2f}")

    # ---- Holm over the four T-N primary tests
    tn = [t for t in primary_tests if "T-N" in t[0]]
    adj = holm([t[1] for t in tn])
    out.append("\n## Primary tests (all units, J-lens, Holm-corrected over 4 T-N tests)\n")
    for (name, p, ci), pa in zip(tn, adj):
        out.append(f"- {name}: {fmt(ci)}, p={p:.4f}, Holm p={pa:.4f}")
    for name, p, ci in primary_tests:
        if "R-N" in name:
            out.append(f"- {name}: {fmt(ci)}, p={p:.4f}")

    # ---- decision per family (cue position, pre-registered rule)
    out.append("\n## Pre-registered decision (cue position)\n")
    for fam in ("F1", "F2"):
        tn_ci = next((c for n, _, c in primary_tests if n == f"{fam} cue T-N"), None)
        rn_ci = next((c for n, _, c in primary_tests if n.startswith(f"{fam} cue R-N")), None)
        if tn_ci is None:
            continue
        tn_adj = adj[[t[0] for t in tn].index(f"{fam} cue T-N")]
        if tn_ci[1] > 0 and rn_ci[1] > 0 and tn_adj < 0.05:
            verdict = "SUPPORTED"
        elif tn_ci[2] < 0.5 * rn_ci[0]:
            verdict = "CONTRADICTED"
        else:
            verdict = "INCONCLUSIVE"
        out.append(f"- {fam}: T-N {fmt(tn_ci)} (Holm p={tn_adj:.4f}), R-N {fmt(rn_ci)} -> **{verdict}**")

    # ---- ablation
    out.append("\n## Ablation (mid band; J-space top-10 minus norm-matched random-token control)\n")
    out.append("| family | arm | J-space drop | matched-control drop | difference |\n|---|---|---|---|---|")
    for fam in ("F1", "F2"):
        arms = ["N", "A", "R"] + PRIMARY_T[fam] + (["T_letter"] if fam == "F2" else [])
        for a in arms:
            rs = [r for r in recs if r["family"] == fam and r["arm"] == a and "ablation" in r]
            if not rs:
                continue
            j = [r["ablation"]["topk"]["drops"][0] for r in rs]
            c = [mean(r["ablation"]["random_tokens_matched"]["drops"]) for r in rs]
            out.append(f"| {fam} | {a} | {fmt(boot_ci(j))} | {fmt(boot_ci(c))} | {fmt(boot_ci([x - y for x, y in zip(j, c)]))} |")

    # ---- exploratory: clamp
    out.append("\n## Exploratory: final-token counterfactual patch, with and without J-clamp\n")
    out.append("| family | arm | patch drop | clamped drop | mediated fraction |\n|---|---|---|---|---|")
    for fam in ("F1", "F2"):
        for a in sorted({r["arm"] for r in recs if r["family"] == fam}):
            rs = [r for r in recs if r["family"] == fam and r["arm"] == a]
            pd = mean([eff(r, "final_patch") for r in rs])
            cd = mean([eff(r, "final_patch:clamped") for r in rs])
            frac = 1 - cd / pd if pd and not math.isnan(pd) and abs(pd) > 1e-6 else float("nan")
            out.append(f"| {fam} | {a} | {pd:+.2f} | {cd:+.2f} | {frac:.2f} |")

    # ---- readout (descriptive)
    out.append("\n## Readout (descriptive): share of units where X has rank <= 10 at some layer in the swap band\n")
    neutral_path = args.jsonl.replace(".jsonl", "_neutral.json")
    try:
        nj = json.load(open(neutral_path))
        band = nj["swap_layers"]
        out.append(f"Swap band: L{band[0]}–L{band[-1]}.\n")
    except FileNotFoundError:
        nj, band = None, list(range(5, 15))
    out.append("| family | arm | reader | cue hit | cue FP (other X) | final hit | final FP |\n|---|---|---|---|---|---|---|")
    for fam in ("F1", "F2"):
        for a in sorted({r["arm"] for r in recs if r["family"] == fam}):
            rs = [r for r in recs if r["family"] == fam and r["arm"] == a]
            for rd in ("jlens", "jpp", "rlens", "logit"):
                if rd not in rs[0]["readout"]:
                    continue
                ch = mean([min(r["readout"][rd]["cue_best_rank"][l] for l in band) <= 10 for r in rs])
                cf = mean([max(r["readout"][rd]["cue_fp10"][l] for l in band) for r in rs])
                fh = mean([min(r["readout"][rd]["final_rank"][l] for l in band) <= 10 for r in rs])
                ff = mean([max(r["readout"][rd]["final_fp10"][l] for l in band) for r in rs])
                out.append(f"| {fam} | {a} | {rd} | {ch:.2f} | {cf:.2f} | {fh:.2f} | {ff:.2f} |")
    if nj:
        out.append("\nNeutral-prompt base rate (J-lens, per position, max over swap band) of each concept "
                   "token reaching rank <= 10:\n")
        for fam, d in nj["neutral_hit10_rate_per_position"].items():
            rates = sorted(((max(v[l] for l in band), x) for x, v in d.items()), reverse=True)
            out.append(f"- {fam}: mean {mean([r for r, _ in rates]):.4f}; highest: "
                       + ", ".join(f"{x} {r:.3f}" for r, x in rates[:5]))

    text = "\n".join(out) + "\n"
    if args.out:
        open(args.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
