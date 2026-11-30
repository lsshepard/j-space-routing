"""Pre-registered analysis for Phase 1b (docs/phase1b_preregistration.md).

Usage: python -m jspace.analyze_p1b results/p1b/llama3.1-8b-it.jsonl [--out report.md]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

from jspace.analyze_p1 import PRIMARY_T, SCORED_FOR_CORRECTNESS, boot_ci, boot_p_two_sided, fmt, holm, mean


def per_record(r, cond, field="shift", summary="mean"):
    """Partner-averaged effect for one record. cond: jlens | random | answer | jlens_band.
    summary over single layers: 'mean' (primary) or 'max' (secondary)."""
    vals = []
    for s in r.get("swaps", []):
        if cond == "jlens_band":
            vals.append(float(s["jlens_band"][field]))
            continue
        xs = [float(x[field]) for x in s.get(cond, [])]
        if not xs:
            continue
        vals.append(sum(xs) / len(xs) if summary == "mean" else max(xs))
    return mean(vals) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.jsonl)]
    model = args.jsonl.split("/")[-1].replace(".jsonl", "")
    out = [f"# Phase 1b analysis: {model}\n",
           "Primary metric: shift of the logit difference (partner answer minus clean answer) caused by "
           "the J-lens X-swap at the cue tokens, at single layers, averaged over the swap band and over "
           "partners. Positive = the output moves towards what the partner prompt would produce. "
           "Brackets: 95% bootstrap CI over units.\n"]

    # behaviour and confidence
    g = defaultdict(list)
    for r in recs:
        g[(r["family"], r["arm"])].append(r)
    out.append("## Behaviour and clean confidence\n\n| family | arm | n | acc | median clean log-prob | median margin |\n|---|---|---|---|---|---|")
    for k in sorted(g):
        rs = g[k]
        lps = sorted(r["clean_lp"] for r in rs)
        ms = sorted(r["clean_margin"] for r in rs)
        out.append(f"| {k[0]} | {k[1]} | {len(rs)} | {mean([r['correct'] for r in rs]):.2f} | "
                   f"{lps[len(lps) // 2]:+.2f} | {ms[len(ms) // 2]:+.2f} |")

    units = defaultdict(dict)
    for r in recs:
        units[(r["family"], r["item"], r["X"])][r["arm"]] = r

    def arm_val(u, fam, arm, cond, field="shift", summary="mean"):
        arms = PRIMARY_T[fam] if arm == "T" else [arm]
        vals = [per_record(u[a], cond, field, summary) for a in arms if a in u]
        return mean(vals) if vals else float("nan")

    def unit_correct(fam, u):
        return all(u.get(a, {}).get("correct", False) for a in SCORED_FOR_CORRECTNESS[fam])

    primary = {}
    for subset in ("all", "correct"):
        out.append(f"\n## {'All units' if subset == 'all' else 'Units correct in all scored arms'}\n")
        for fam in ("F1", "F2"):
            us = [u for (f, _, _), u in units.items() if f == fam and (subset == "all" or unit_correct(f, u))]
            arms = ["N", "A", "R", "T"] if fam == "F1" else ["N", "R", "T"]
            out.append(f"\n### {fam} (n units = {len(us)})\n")
            out.append("| condition | metric | " + " | ".join(arms) + " |\n|---|---|" + "---|" * len(arms))
            rows = [("jlens", "shift", "mean"), ("jlens", "shift", "max"), ("random", "shift", "mean"),
                    ("answer", "shift", "mean"), ("jlens_band", "shift", "mean"),
                    ("jlens", "flip", "mean"), ("jlens", "drop", "mean")]
            for cond, field, summ in rows:
                cells = []
                for a in arms:
                    v = [arm_val(u, fam, a, cond, field, summ) for u in us]
                    v = [x for x in v if not math.isnan(x)]
                    cells.append(fmt(boot_ci(v)) if len(v) >= 3 else "—")
                lab = {"mean": "layer-mean", "max": "layer-max"}[summ]
                out.append(f"| {cond} | {field} ({lab}) | " + " | ".join(cells) + " |")

            out.append("\nContrasts (primary metric):\n")
            cons = [("T-N", "T", "N"), ("R-N", "R", "N"), ("T-R", "T", "R")] + ([("A-R", "A", "R"), ("A-N", "A", "N")] if fam == "F1" else [])
            for name, a1, a2 in cons:
                d = [arm_val(u, fam, a1, "jlens") - arm_val(u, fam, a2, "jlens") for u in us]
                d = [x for x in d if not math.isnan(x)]
                ci, p = boot_ci(d), boot_p_two_sided(d)
                out.append(f"- {name}: {fmt(ci)} (p={p:.4f}, n={len(d)})")
                if subset == "all":
                    primary[(fam, name)] = (ci, p)
                # control: the same contrast for the random swap
                dr = [arm_val(u, fam, a1, "random") - arm_val(u, fam, a2, "random") for u in us]
                dr = [x for x in dr if not math.isnan(x)]
                out.append(f"  - same contrast, random swap: {fmt(boot_ci(dr))}")
            d = [arm_val(u, fam, "T", "jlens") - arm_val(u, fam, "T", "answer") for u in us]
            d = [x for x in d if not math.isnan(x)]
            out.append(f"- T arm, X-swap minus answer-swap: {fmt(boot_ci(d))} (n={len(d)})")
            for a in arms:
                d = [arm_val(u, fam, a, "jlens") - arm_val(u, fam, a, "random") for u in us]
                d = [x for x in d if not math.isnan(x)]
                out.append(f"- {a} arm, J-lens minus random: {fmt(boot_ci(d))}")

        # per-layer profile (descriptive)
        if subset == "all":
            out.append("\n### Per-layer J-lens shift (descriptive, all units)\n")
            L = recs[0]["swaps"][0]["layers"]
            out.append("| family | arm | " + " | ".join(f"L{l}" for l in L) + " |\n|---|---|" + "---|" * len(L))
            for k in sorted(g):
                prof = []
                for j in range(len(L)):
                    prof.append(mean([mean([s["jlens"][j]["shift"] for s in r["swaps"]]) for r in g[k] if r["swaps"]]))
                out.append(f"| {k[0]} | {k[1]} | " + " | ".join(f"{x:+.2f}" for x in prof) + " |")

    # decision
    fams = ("F1", "F2")
    ps = [primary[(f, "T-N")][1] for f in fams]
    adj = holm(ps)
    out.append("\n## Pre-registered decision (Holm over the 2 T-N tests)\n")
    for f, pa in zip(fams, adj):
        tn, rn = primary[(f, "T-N")][0], primary[(f, "R-N")][0]
        if tn[1] > 0 and rn[1] > 0 and pa < 0.05:
            v = "SUPPORTED"
        elif tn[2] < 0.5 * rn[0]:
            v = "CONTRADICTED"
        else:
            v = "INCONCLUSIVE"
        out.append(f"- {f}: T-N {fmt(tn)} (Holm p={pa:.4f}), R-N {fmt(rn)} -> **{v}**")

    text = "\n".join(out) + "\n"
    if args.out:
        open(args.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
