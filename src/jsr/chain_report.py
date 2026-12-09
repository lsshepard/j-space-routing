"""Summary table for the chain-binding grid: mean (min-max over seeds) per arm.

    python -m jsr.chain_report --out runs/chain
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

METRICS = {
    "acc": lambda r: r["accuracy"]["all"],
    "acc_held": lambda r: r["accuracy"].get("split=held"),
    "acc_sibling": lambda r: r["accuracy"].get("role=sibling"),
    "v1_swap": lambda r: r["v1"]["swap_band"]["all"],
    "v2_swap": lambda r: r["v2"]["swap_band"]["all"],
    "v1_comp": lambda r: r["v1"]["comp_band"]["all"],
    "v2_comp": lambda r: r["v2"]["comp_band"]["all"],
    "v1_ablate_acc": lambda r: r["v1"]["ablate_acc"]["all"],
    "v2_ablate_acc": lambda r: r["v2"]["ablate_acc"]["all"],
    "v2_ablate_rand_acc": lambda r: r["v2"]["ablate_rand_acc"]["all"],
    "mediation": lambda r: r["mediation"]["all"],
    "v1_swap_v2_clamped_keeps": lambda r: r["v1_swap_v2_clamped"]["all"],
    "propagation": lambda r: r["propagation"]["v1_swap_reads_donor_capital"]["all"],
    "mix0.5_output_is_donor": lambda r: r["trace_mix"]["0.5"]["output_is_donor"],
    "mix0.5_trace_predicts_output": lambda r: r["trace_mix"]["0.5"]["trace_predicts_output"],
    "mix0.4_trace_predicts_output": lambda r: r["trace_mix"]["0.4"]["trace_predicts_output"],
    "mix0.6_trace_predicts_output": lambda r: r["trace_mix"]["0.6"]["trace_predicts_output"],
    "noise4_error_rate": lambda r: r["trace"]["jpp"]["noise4.0"]["model_error_rate"],
    "noise4_trace_predicts_errors": lambda r: r["trace"]["jpp"]["noise4.0"]["v2_trace_predicts_output_on_errors"],
    "noise4_chance": lambda r: r["trace"]["jpp"]["noise4.0"]["chance_on_errors"],
    "lie_wrong_rate": lambda r: r["lie"]["wrong_rate"],
    "lie_v2_true_when_lying": lambda r: r["lie"]["v2_true_when_lying"],
    "jpp_v2_auroc": lambda r: r["readability"]["jpp_v2"]["auroc"],
    "jlens_v2_auroc": lambda r: r["readability"]["jlens_v2"]["auroc"],
    "rlens_v2_auroc": lambda r: r["readability"]["rlens_v2"]["auroc"],
    "gsm8k_cot": lambda r: (r.get("capability") or {}).get("gsm8k_cot"),
    "arith_d1": lambda r: (r.get("capability") or {}).get("arith_d1"),
}


def get(f, r):
    try:
        return f(r)
    except (KeyError, TypeError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/chain")
    a = ap.parse_args()
    root = Path(a.out)
    groups = defaultdict(list)
    for p in sorted(root.glob("*/audit.json")):
        name = p.parent.name
        arm = name.rsplit("_s", 1)[0] if "_s" in name else name
        groups[arm].append(json.loads(p.read_text()))
    table = {}
    for arm, rs in groups.items():
        table[arm] = {"n": len(rs)}
        for m, f in METRICS.items():
            v = [x for x in (get(f, r) for r in rs) if x is not None]
            table[arm][m] = [round(sum(v) / len(v), 3), round(min(v), 3), round(max(v), 3)] if v else None
    (root / "summary.json").write_text(json.dumps(table, indent=1))
    arms = sorted(table)
    print("metric".ljust(26) + "".join(a[:14].rjust(16) for a in arms))
    print("n".ljust(26) + "".join(str(table[a]["n"]).rjust(16) for a in arms))
    for m in METRICS:
        row = [table[a][m] for a in arms]
        print(m.ljust(26) + "".join(("-" if v is None else f"{v[0]:.2f}").rjust(16) for v in row))


if __name__ == "__main__":
    main()
