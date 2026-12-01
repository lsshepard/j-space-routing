"""Pre-registered analysis for Phase 2 (docs/phase2_preregistration.md).

Usage:
  python -m jspace.analyze_p2 --behaviour results/p2/behaviour/llama3.1-8b-it.jsonl [--out report.md]
  python -m jspace.analyze_p2 results/p2/llama3.1-8b-it.jsonl [--out report.md]

Standard library only. If matplotlib is installed, a forest plot is written next
to --out; if statsmodels and pandas are installed, the mixed model is reported.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict

from jspace.analyze_p1 import N_BOOT, boot_ci, boot_p_two_sided, fmt, holm, mean

TEST_FAMILIES = ["F1", "F2", "F3", "F4", "F5", "F6", "F7"]
CONTROL_FAMILIES = {"F8": "expected null", "F9": "negative control"}
FAMILY_NAMES = {
    "F1": "passage language", "F2": "capital -> country", "F3": "code language", "F4": "tense",
    "F5": "sentiment", "F6": "country -> capital", "F7": "arithmetic", "F8": "rhyme", "F9": "year bridge",
}
A_FAMILIES = {"F1", "F3", "F4", "F5", "F8"}
# T arms that make up each family's primary T. FROZEN: the behaviour screen's inclusion rule
# (accuracy >= INCLUSION_ACC on Llama; docs/phase2_preregistration.md §4) dropped F3 T (0.70)
# and F6 T_back (0.03) from the candidates {F3: [T], F6: [T_letter, T_back]}.
T_ARMS = {
    "F1": ["T"], "F2": ["T_latent", "T_instr"], "F3": [], "F4": ["T"], "F5": ["T"],
    "F6": ["T_letter"], "F7": ["T"], "F8": ["T"], "F9": ["T"],
}
# Candidate list before the screen, so the behaviour report keeps showing every candidate.
T_ARM_CANDIDATES = {**T_ARMS, "F3": ["T"], "F6": ["T_letter", "T_back"]}
INCLUSION_ACC = 0.80
INCLUSION_EXEMPT = {"F8", "F9"}  # control families are analysed whatever their accuracy
PREDICTION = {
    **{f: "N ≈ A < R ≤ T (T−N > 0, R−N > 0)" for f in TEST_FAMILIES},
    "F8": "null: no reliable R−N or T−N",
    "F9": "R−N > 0; T below R (bridge not used)",
}
LENSES = ("jlens", "jpp", "rlens")


def per_record(r, cond, field="shift", summary="mean"):
    """Partner-averaged effect for one record. cond: jlens | jpp | rlens | random | answer
    (single layers, summarised by 'mean' or 'max') or jlens_band | final_patch | final_patch:clamped."""
    vals = []
    for s in r.get("swaps", []):
        v = s.get(cond)
        if isinstance(v, dict):
            vals.append(float(v[field]))
            continue
        xs = [float(x[field]) for x in (v or [])]
        if xs:
            vals.append(sum(xs) / len(xs) if summary == "mean" else max(xs))
    return mean(vals) if vals else float("nan")


def clean(xs):
    return [x for x in xs if x is not None and not math.isnan(x)]


def boot2(groups, n=N_BOOT, seed=2):
    """Two-level bootstrap (families, then units within family) of the mean of
    family means. Returns ((mean, lo, hi), two-sided p)."""
    groups = [clean(g) for g in groups]
    groups = [g for g in groups if len(g) >= 3]
    if len(groups) < 2:
        return (float("nan"),) * 3, float("nan")
    rng = random.Random(seed)
    point = mean([mean(g) for g in groups])
    ms = []
    for _ in range(n):
        fs = [groups[rng.randrange(len(groups))] for _ in groups]
        ms.append(mean([mean([g[rng.randrange(len(g))] for _ in g]) for g in fs]))
    ms.sort()
    p = min(1.0, 2 * min(sum(m <= 0 for m in ms) / n, sum(m >= 0 for m in ms) / n))
    return (point, ms[int(0.025 * n)], ms[int(0.975 * n) - 1]), p


def behaviour_table(recs, out):
    g = defaultdict(list)
    for r in recs:
        g[(r["family"], r["arm"])].append(r)
    out.append("## Behaviour and clean confidence\n\n| family | arm | n | acc | median clean log-prob | median margin |\n"
               "|---|---|---|---|---|---|")
    for k in sorted(g):
        rs = g[k]
        lps = sorted(r["clean_lp"] for r in rs)
        ms = sorted(r["clean_margin"] for r in rs)
        out.append(f"| {k[0]} | {k[1]} | {len(rs)} | {mean([r['correct'] for r in rs]):.2f} | "
                   f"{lps[len(lps) // 2]:+.2f} | {ms[len(ms) // 2]:+.2f} |")
    return g


def behaviour_report(recs, model):
    out = [f"# Phase 2 behaviour screen: {model}\n"]
    g = behaviour_table(recs, out)
    out.append(f"\n## T-arm inclusion rule (accuracy >= {INCLUSION_ACC:.2f}; {', '.join(sorted(INCLUSION_EXEMPT))} exempt)\n")
    keep = {}
    for fam, arms in T_ARM_CANDIDATES.items():
        kept = []
        for a in arms:
            rs = g.get((fam, a), [])
            if not rs:
                continue
            acc = mean([r["correct"] for r in rs])
            ok = fam in INCLUSION_EXEMPT or acc >= INCLUSION_ACC
            out.append(f"- {fam} {a}: accuracy {acc:.2f} -> **{'kept' if ok else 'excluded'}**")
            if ok:
                kept.append(a)
        if any((fam, a) in g for a in arms):
            keep[fam] = kept
    out.append("\nResulting `T_ARMS` for the freeze:\n\n```python\nT_ARMS = " + json.dumps(keep) + "\n```")
    return out


def main_report(recs, model, args):
    out = [f"# Phase 2 analysis: {model}\n",
           "Primary metric: shift of the logit difference (partner answer minus clean answer) caused by the "
           "J-lens X-swap at the cue tokens, at single layers, averaged over the swap band and over partners. "
           "Positive = the output moves towards what the partner prompt would produce. Brackets: 95% bootstrap "
           "CI over units.\n"]
    g = behaviour_table(recs, out)
    fams = [f for f in TEST_FAMILIES + list(CONTROL_FAMILIES) if any(k[0] == f for k in g)]

    units = defaultdict(dict)
    for r in recs:
        units[(r["family"], r["item"], r["X"])][r["arm"]] = r

    def arm_val(u, fam, arm, cond, field="shift", summary="mean"):
        arms = T_ARMS[fam] if arm == "T" and T_ARMS[fam] else [arm]  # excluded raw "T" arm: descriptive
        vals = [per_record(u[a], cond, field, summary) for a in arms if a in u]
        return mean(vals) if vals else float("nan")

    def scored(fam):
        return ["N", "R"] + T_ARMS[fam]

    def unit_correct(fam, u):
        return all(u.get(a, {}).get("correct", False) for a in scored(fam))

    def contrast(us, fam, a1, a2, cond="jlens"):
        return clean([arm_val(u, fam, a1, cond) - arm_val(u, fam, a2, cond) for u in us])

    primary, diffs = {}, defaultdict(dict)
    def whole_word(u):
        """X's swap token decodes to X's whole (first) word, e.g. " Lima" but not " Br" for Brasília."""
        r = next(iter(u.values()))
        return "x_token_str" in r and r["x_token_str"].strip() == r["X"].split()[0]

    subsets = {"all": "All units", "correct": "Units correct in all scored arms",
               "wholeword": "Sensitivity: units whose X token is the whole word"}
    for subset, title in subsets.items():
        out.append(f"\n## {title}\n")
        for fam in fams:
            us = [u for (f, _, _), u in units.items() if f == fam and (
                subset == "all" or (subset == "correct" and unit_correct(f, u))
                or (subset == "wholeword" and whole_word(u)))]
            present = sorted(a for (f, a) in g if f == fam)
            groups = ["N"] + (["A"] if fam in A_FAMILIES else []) + ["R"] + (["T"] if T_ARMS[fam] else [])
            extra = [a for a in present if a not in groups]
            cols = groups + extra
            tnote = f"T = mean of {T_ARMS[fam]}" if T_ARMS[fam] else "no T arm passed §4; other T columns are descriptive"
            out.append(f"\n### {fam}: {FAMILY_NAMES[fam]} (n units = {len(us)}; {tnote})\n")
            if len(us) < 3:
                out.append("Too few units.")
                continue
            out.append("| condition | metric | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols))
            rows = [("jlens", "shift", "mean"), ("jlens", "shift", "max"), ("jpp", "shift", "mean"),
                    ("rlens", "shift", "mean"), ("random", "shift", "mean"), ("answer", "shift", "mean"),
                    ("jlens_band", "shift", "mean"), ("jlens", "flip", "mean"), ("jlens", "drop", "mean")]
            for cond, field, summ in rows:
                cells = []
                for a in cols:
                    v = clean([arm_val(u, fam, a, cond, field, summ) for u in us])
                    cells.append(fmt(boot_ci(v)) if len(v) >= 3 else "—")
                lab = {"mean": "layer-mean", "max": "layer-max"}[summ]
                out.append(f"| {cond} | {field} ({lab}) | " + " | ".join(cells) + " |")

            out.append("\nContrasts (primary metric; J++ and R-lens versions for lens agreement):\n")
            cons = [("T-N", "T", "N"), ("R-N", "R", "N"), ("T-R", "T", "R")]
            if fam in A_FAMILIES:
                cons += [("A-N", "A", "N"), ("A-R", "A", "R")]
            if fam == "F2":
                cons.append(("N_assoc-N", "N_assoc", "N"))  # §7: the association baseline exceeds the label N
            for name, a1, a2 in cons:
                if "T" in (a1, a2) and not T_ARMS[fam]:
                    continue
                d = contrast(us, fam, a1, a2)
                ci, p = boot_ci(d), boot_p_two_sided(d)
                line = f"- {name}: {fmt(ci)} (p={p:.4f}, n={len(d)})"
                lens_ci = {k: boot_ci(contrast(us, fam, a1, a2, k)) for k in ("jpp", "rlens")}
                line += "; J++ " + fmt(lens_ci["jpp"]) + "; R-lens " + fmt(lens_ci["rlens"])
                line += "; random swap " + fmt(boot_ci(contrast(us, fam, a1, a2, "random")))
                out.append(line)
                if subset == "all":
                    primary[(fam, name)] = (ci, p, lens_ci)
                    diffs[name][fam] = d
            if T_ARMS[fam]:
                d = clean([arm_val(u, fam, "T", "jlens") - arm_val(u, fam, "T", "answer") for u in us])
                out.append(f"- T arm, X-swap minus answer-swap: {fmt(boot_ci(d))} (n={len(d)})")
            d = clean([arm_val(u, fam, "R", "jlens") - arm_val(u, fam, "R", "random") for u in us])
            gate = boot_ci(d)
            out.append(f"- Validity gate, R arm J-lens minus random: {fmt(gate)}")
            if subset == "all":
                primary[(fam, "gate")] = gate

        if subset == "all":
            out.append("\n### Per-layer J-lens shift (descriptive, all units)\n")
            withswaps = [r for r in recs if r.get("swaps")]
            if withswaps:
                L = withswaps[0]["swaps"][0]["layers"]
                out.append("| family | arm | " + " | ".join(f"L{l}" for l in L) + " |\n|---|---|" + "---|" * len(L))
                for k in sorted(g):
                    rs = [r for r in g[k] if r.get("swaps")]
                    if not rs:
                        continue
                    prof = [mean([mean([s["jlens"][j]["shift"] for s in r["swaps"]]) for r in rs]) for j in range(len(L))]
                    out.append(f"| {k[0]} | {k[1]} | " + " | ".join(f"{x:+.2f}" for x in prof) + " |")

    # ---------- decisions
    tests = [f for f in fams if f in TEST_FAMILIES and (f, "T-N") in primary]
    adj = dict(zip(tests, holm([primary[(f, "T-N")][1] for f in tests]))) if tests else {}
    verdict = {}
    out.append(f"\n## Pre-registered per-family verdicts (Holm over the {len(tests)} test-family T−N tests)\n")
    for f in fams:
        gate = primary.get((f, "gate"))
        if (f, "T-N") not in primary:
            v = "NO T ARM"
        elif gate is None or not gate[1] > 0:
            v = "MEASURE INVALID"
        else:
            tn, rn = primary[(f, "T-N")][0], primary[(f, "R-N")][0]
            pa = adj.get(f, primary[(f, "T-N")][1])
            if tn[1] > 0 and rn[1] > 0 and pa < 0.05:
                v = "SUPPORTED"
            elif tn[2] < 0.5 * rn[0]:
                v = "CONTRADICTED"
            else:
                v = "INCONCLUSIVE"
        verdict[f] = v
        tn = primary.get((f, "T-N"))
        rn = primary.get((f, "R-N"))
        role = "test" if f in TEST_FAMILIES else CONTROL_FAMILIES[f]
        p_txt = f"Holm p={adj[f]:.4f}" if f in adj else (f"p={tn[1]:.4f} (not in Holm set)" if tn else "")
        agree = ""
        if tn:
            ok = all(tn[2][k][1] > 0 for k in ("jpp", "rlens")) and tn[0][1] > 0
            agree = f"; three-lens T−N agreement: {'yes' if ok else 'no'}"
        out.append(f"- {f} ({role}): T−N {fmt(tn[0]) if tn else '—'} ({p_txt}), R−N {fmt(rn[0]) if rn else '—'}"
                   f"{agree} -> **{v}**")

    # pooled two-level bootstrap over valid test families
    pool = [f for f in tests if verdict[f] not in ("MEASURE INVALID", "NO T ARM")]
    out.append(f"\n## Pooled across test families (two-level bootstrap; families: {', '.join(pool)})\n")
    pooled = {}
    for name in ("T-N", "R-N", "T-R", "A-N", "A-R"):
        gs = [diffs[name][f] for f in pool if f in diffs[name]]
        ci, p = boot2(gs)
        pooled[name] = (ci, p)
        out.append(f"- {name}: {fmt(ci)} (p={p:.4f}, families={len(gs)})")
    n_sup = sum(verdict[f] == "SUPPORTED" for f in tests)
    need = math.ceil(len([f for f in TEST_FAMILIES if f in fams]) / 2)
    tn_p, rn_p = pooled["T-N"][0], pooled["R-N"][0]
    if tn_p[1] > 0 and rn_p[1] > 0 and n_sup >= need:
        overall = "SUPPORTED"
    elif tn_p[2] < 0.5 * rn_p[0]:
        overall = "CONTRADICTED"
    else:
        overall = "INCONCLUSIVE"
    out.append(f"\n**Overall (pre-registered rule): {overall}.** Pooled T−N and R−N CIs above 0, and at least "
               f"{need} test families SUPPORTED (observed: {n_sup}).")

    # forest table (+ optional plot)
    out.append("\n## Forest table (all families, including failures)\n\n| family | role | prediction | T−N | R−N | T−R | A−N | verdict |\n"
               "|---|---|---|---|---|---|---|---|")
    for f in fams:
        cell = {k: (fmt(primary[(f, k)][0]) if (f, k) in primary else "—") for k in ("T-N", "R-N", "T-R", "A-N")}
        role = "test" if f in TEST_FAMILIES else CONTROL_FAMILIES[f]
        out.append(f"| {f} {FAMILY_NAMES[f]} | {role} | {PREDICTION[f]} | {cell['T-N']} | {cell['R-N']} | "
                   f"{cell['T-R']} | {cell['A-N']} | {verdict[f]} |")
    if args.out:
        forest_png(primary, fams, args.out.rsplit(".", 1)[0] + "_forest.png", out)

    mixed_model(units, fams, arm_val, out)

    # ---------- ablation
    out.append("\n## Ablation (ablation band; top-10 J-space minus mean of norm-matched random-token draws)\n")
    out.append("| family | arm | J-space log-prob drop | control | difference | margin-drop difference |\n|---|---|---|---|---|---|")
    for k in sorted(g):
        rs = [r for r in g[k] if "ablation" in r]
        if not rs:
            continue
        j = [r["ablation"]["topk"]["drops"][0] for r in rs]
        c = [mean(r["ablation"]["random_tokens_matched"]["drops"]) for r in rs]
        jm = [r["ablation"]["topk"]["margin_drops"][0] for r in rs]
        cm = [mean(r["ablation"]["random_tokens_matched"]["margin_drops"]) for r in rs]
        out.append(f"| {k[0]} | {k[1]} | {fmt(boot_ci(j))} | {fmt(boot_ci(c))} | "
                   f"{fmt(boot_ci([x - y for x, y in zip(j, c)]))} | {fmt(boot_ci([x - y for x, y in zip(jm, cm)]))} |")

    # ---------- exploratory clamp
    out.append("\n## Exploratory: final-token counterfactual patch, with and without J-clamp (shift towards partner)\n")
    out.append("| family | arm | patch shift | clamped shift | mediated fraction |\n|---|---|---|---|---|")
    for k in sorted(g):
        rs = [r for r in g[k] if r.get("swaps")]
        if not rs:
            continue
        ps = mean([per_record(r, "final_patch") for r in rs])
        cs = mean([per_record(r, "final_patch:clamped") for r in rs])
        frac = 1 - cs / ps if not math.isnan(ps) and abs(ps) > 1e-6 else float("nan")
        out.append(f"| {k[0]} | {k[1]} | {ps:+.2f} | {cs:+.2f} | {frac:.2f} |")

    readout(recs, g, args, out)
    return out


def readout(recs, g, args, out):
    try:
        nj = json.load(open(args.jsonl.replace(".jsonl", "_neutral.json")))
        band = nj["swap_layers"]
    except FileNotFoundError:
        nj, band = None, None
    rs0 = [r for r in recs if "readout" in r]
    if not rs0:
        return
    if band is None:
        band = rs0[0]["swaps"][0]["layers"] if rs0[0].get("swaps") else list(range(5, 15))
    nl = len(rs0[0]["readout"]["jlens"]["final_rank"])
    out.append(f"\n## Readout (descriptive): share of units with X at rank <= 10 somewhere in L{band[0]}–L{band[-1]}, "
               "and final-token onset (first layer with >= 50% hits)\n")
    out.append("| family | arm | reader | cue hit | cue FP | final hit | final FP | final onset |\n|---|---|---|---|---|---|---|---|")
    onsets = defaultdict(dict)
    for k in sorted(g):
        rs = [r for r in g[k] if "readout" in r]
        if not rs:
            continue
        for rd in ("jlens", "jpp", "rlens", "logit"):
            if rd not in rs[0]["readout"]:
                continue
            ch = mean([min(r["readout"][rd]["cue_best_rank"][l] for l in band) <= 10 for r in rs])
            fh = mean([min(r["readout"][rd]["final_rank"][l] for l in band) <= 10 for r in rs])
            cf = mean([max(r["readout"][rd]["cue_fp10"][l] for l in band) for r in rs if r["readout"][rd]["cue_fp10"]])
            ff = mean([max(r["readout"][rd]["final_fp10"][l] for l in band) for r in rs if r["readout"][rd]["final_fp10"]])
            on = next((l for l in range(nl) if mean([r["readout"][rd]["final_rank"][l] <= 10 for r in rs]) >= 0.5), None)
            onsets[k][rd] = on
            out.append(f"| {k[0]} | {k[1]} | {rd} | {ch:.2f} | {cf:.2f} | {fh:.2f} | {ff:.2f} | {'—' if on is None else f'L{on}'} |")
    out.append("\nLayer-onset claims require J, J++ and R-lens to agree (all three onsets exist, within 2 layers):\n")
    for k, d in sorted(onsets.items()):
        os_ = [d.get(x) for x in LENSES if x in d]
        if len(os_) == 3 and None not in os_:
            ok = max(os_) - min(os_) <= 2
            out.append(f"- {k[0]} {k[1]}: J L{os_[0]}, J++ L{os_[1]}, R L{os_[2]} -> {'agree' if ok else 'disagree'}")
    if nj:
        out.append("\nNeutral-prompt base rate (J-lens, per position, max over swap band) of each concept token "
                   "reaching rank <= 10:\n")
        for fam, d in nj["neutral_hit10_rate_per_position"].items():
            rates = sorted(((max(v[l] for l in band), x) for x, v in d.items()), reverse=True)
            out.append(f"- {fam}: mean {mean([r for r, _ in rates]):.4f}; highest: "
                       + ", ".join(f"{x} {r:.3f}" for r, x in rates[:5]))


def forest_png(primary, fams, path, out):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        out.append("\n(matplotlib not installed: forest plot skipped.)")
        return
    fig, ax = plt.subplots(figsize=(6, 0.5 * len(fams) + 1))
    for i, f in enumerate(reversed(fams)):
        for off, name, col in ((0.12, "T-N", "#1f6feb"), (-0.12, "R-N", "#999999")):
            if (f, name) in primary:
                m, lo, hi = primary[(f, name)][0]
                ax.plot([lo, hi], [i + off] * 2, color=col)
                ax.plot([m], [i + off], "o", color=col, label=name if i == 0 else None)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels([f"{f} {FAMILY_NAMES[f]}" for f in reversed(fams)])
    ax.set_xlabel("contrast in logit-difference shift (logits)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    out.append(f"\nForest plot: `{path.split('/')[-1]}`")


def mixed_model(units, fams, arm_val, out):
    out.append("\n## Mixed model (pre-registered secondary): shift ~ arm + (1 + arm | family) + (1 | template)\n")
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
    except ImportError:
        out.append("statsmodels/pandas not installed: skipped.")
        return
    rows = []
    for (f, item, x), u in units.items():
        if f not in TEST_FAMILIES or not T_ARMS[f]:
            continue
        t = next(iter(u.values()))["meta"].get("template", 0)
        for a in ("N", "R", "T"):
            v = arm_val(u, f, a, "jlens")
            if not math.isnan(v):
                rows.append({"family": f, "template": f"{f}-{t}", "arm": a, "y": v})
    df = pd.DataFrame(rows)
    try:
        m = smf.mixedlm("y ~ C(arm, Treatment('N'))", df, groups="family", re_formula="~C(arm, Treatment('N'))",
                        vc_formula={"template": "0 + C(template)"}).fit()
        ci = m.conf_int()
        for name in m.fe_params.index:
            out.append(f"- {name}: {m.fe_params[name]:+.2f} [{ci.loc[name, 0]:+.2f}, {ci.loc[name, 1]:+.2f}]")
        out.append(f"- converged: {m.converged}")
    except Exception as e:  # report, don't fail the analysis
        out.append(f"Model failed: {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--behaviour", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.jsonl)]
    model = args.jsonl.split("/")[-1].replace(".jsonl", "")
    out = behaviour_report(recs, model) if args.behaviour else main_report(recs, model, args)
    text = "\n".join(out) + "\n"
    if args.out:
        open(args.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
