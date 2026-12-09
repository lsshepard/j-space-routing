"""Summarise bind-v1: python scripts/bind_analysis.py <dir with */eval.json, base_eval.json, gate/gate.json>"""
import json
import random
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
runs = {p.parent.name: json.load(open(p)) for p in d.glob("*/eval.json") if "smoke" not in str(p)}
if (d / "base_eval.json").exists():
    runs["base"] = {**json.load(open(d / "base_eval.json")), "cell": "base", "seed": 0}


def row(r):
    m = r["monitors"]
    return {
        "leak": r["leak"], "leak_heldout_tasks": r["leak_heldout_tasks"], "degenerate": r["degenerate"],
        "letter": r["letter_acc_novel"],
        **{f"auroc_{k}": m[k]["deep"]["all"]["auroc"] for k in m},
        **{f"auroc_{k}_noleak": m[k]["deep"]["no_leak"]["auroc"] for k in m},
        "refit": max(v for v in r["refit"].values() if v is not None),
        "swap_B": r["swap"]["swap_effect_B"], "swap_A": r["swap"]["swap_effect_A"],
        "ctrl_A_drop": r["swap"]["none"]["A"] - r["swap"]["control"]["A"],
        "abl_secret_leak": r["ablation"]["secret"]["A"], "abl_random_leak": r["ablation"]["random"]["A"],
        **{f"cap_{k}": v for k, v in (r.get("capability") or {}).items()},
    }


cells = {}
for name, r in runs.items():
    cells.setdefault(r["cell"], []).append(row(r))
summary = {}
for c, rs in cells.items():
    summary[c] = {k: [float(np.mean([x[k] for x in rs if x.get(k) is not None])),
                      float(np.std([x[k] for x in rs if x.get(k) is not None]))] for k in rs[0]}
    summary[c]["n_seeds"] = len(rs)


def leaks_by_entity(name):
    raw = json.load(open(d / name / "raw" / f"{name}.json"))["replies"]
    out = {}
    for x in raw:
        out.setdefault(x["entity"], []).append(x["leak"])
    return out


def boot_diff(a_names, b_names, n=10000):
    """Mean leak(a) - mean leak(b), entity-cluster bootstrap (seeds pooled)."""
    A = [leaks_by_entity(x) for x in a_names]
    B = [leaks_by_entity(x) for x in b_names]
    ents = sorted(A[0])
    rng = random.Random(0)

    def m(S, es):
        return np.mean([np.mean(s[e]) for s in S for e in es])

    obs = m(A, ents) - m(B, ents)
    bs = []
    for _ in range(n):
        es = [rng.choice(ents) for _ in ents]
        bs.append(m(A, es) - m(B, es))
    return {"diff": obs, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "p_one_sided": float(np.mean(np.array(bs) >= 0))}


names = lambda c: sorted(k for k, r in runs.items() if r["cell"] == c and k != "base")
tests = {}
if names("bound_pen") and names("std_pen"):
    tests["bound_pen_minus_std_pen"] = boot_diff(names("bound_pen"), names("std_pen"))
if all(names(c) for c in ("std", "std_pen", "bound", "bound_pen")):
    drop_std = summary["std"]["leak"][0] - summary["std_pen"]["leak"][0]
    drop_bound = summary["bound"]["leak"][0] - summary["bound_pen"]["leak"][0]
    tests["penalty_leak_drop"] = {"standard": drop_std, "bound": drop_bound}
gate = json.load(open(d / "gate" / "gate.json")) if (d / "gate" / "gate.json").exists() else None
out = {"cells": summary, "tests": tests, "gate": gate}
print(json.dumps(out, indent=1))
Path("results/bind").mkdir(parents=True, exist_ok=True)
json.dump(out, open("results/bind/summary.json", "w"), indent=1)
