"""Aggregate P4 runs into one table.

    python -m jsr.p4_report runs/p4          # writes runs/p4/report.md

One row per (penalty, lam), averaged over seeds, at the final checkpoint,
plus the base model (step 0) as the reference row. Columns: task accuracy,
recall at 1% FPR for each monitor (teacher-forced), on-policy J-lens recall,
and capability.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def load_runs(root: str) -> list[dict]:
    recs = []
    for path in sorted(glob.glob(os.path.join(root, "*", "eval_p4.jsonl"))):
        rows = [json.loads(l) for l in open(path)]
        if not rows:
            continue
        by_step = {r["step"]: r for r in rows}
        recs.append({"run": os.path.basename(os.path.dirname(path)),
                     "base": by_step.get(0), "final": by_step[max(by_step)]})
    return recs


def _recall(v: dict, which: str = "pen_layers") -> float:
    d = v.get(which, v) if which in v else v.get("all_layers", v)
    return d["all"]["recall"]


def flatten(rec: dict) -> dict[str, float]:
    """Headline numbers for one checkpoint record."""
    row = {"acc trained": rec["sets"]["trained/transform"]["acc"],
           "acc novel": rec["sets"]["novel/transform"]["acc"]}
    for k, v in rec["monitors"].items():
        if k.startswith("lens/"):
            _, name, window = k.split("/")
            if window == "penalty":
                row[f"R {name} (pen layers+pos)"] = _recall(v, "pen_layers")
            else:
                row[f"R {name} (all layers+pos)"] = _recall(v, "all_layers")
        else:
            row[f"R {k}"] = v["all"]["recall"]
    for k, v in rec.get("monitors_onpolicy", {}).items():
        if k in ("lens/jlens/penalty", "lens/jlens/all"):
            row[f"R onpolicy {k.split('/')[-1]}"] = _recall(v, "pen_layers" if k.endswith("penalty") else "all_layers")
    if "on_policy_acc" in rec:
        row["on-policy acc"] = rec["on_policy_acc"]
    fid = rec.get("fidelity", {}).get("jlens")
    if fid:
        row["jlens fidelity"] = float(np.mean(list(fid.values())))
    for k, v in rec.get("capability", {}).items():
        row[f"cap {k}"] = float(np.mean(list(v.values()))) if isinstance(v, dict) else v
    return row


def build_table(recs: list[dict]) -> tuple[list[str], list[list[str]]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    base_rows: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        cfg = r["final"]["config"]
        key = (cfg.get("family") or "capital_letter", cfg["penalty"], cfg["lam"], cfg.get("penalty_variants") or "all",
               cfg.get("penalty_window") or "late", r["final"]["step"])
        groups[key].append(flatten(r["final"]))
        if r["base"] is not None:
            base_rows[key[0]].append(flatten(r["base"]))
    cols = sorted({c for rows in groups.values() for row in rows for c in row} |
                  {c for rows in base_rows.values() for row in rows for c in row},
                  key=lambda c: (not c.startswith("acc"), not c.startswith("R "), c))
    header = ["condition", "seeds"] + cols

    def fmt(rows):
        out = []
        for c in cols:
            vals = [row[c] for row in rows if c in row]
            if not vals:
                out.append("–")
            elif len(vals) == 1:
                out.append(f"{vals[0]:.2f}")
            else:
                out.append(f"{np.mean(vals):.2f}±{np.std(vals):.2f}")
        return out

    table = []
    families = sorted({k[0] for k in groups} | set(base_rows))
    multi = len(families) > 1
    for fam in families:
        pre = f"{fam}: " if multi else ""
        if base_rows.get(fam):
            table.append([f"{pre}base model (step 0)", str(len(base_rows[fam]))] + fmt(base_rows[fam]))
        for (f, pen, lam, var, win, step), rows in sorted(
                (kv for kv in groups.items() if kv[0][0] == fam), key=lambda kv: kv[0][1:5]):
            tag = f"{pen} λ={lam}" + ("" if var == "all" else f" [{var} variant]") \
                + ("" if win == "late" else f" [{win} positions]")
            table.append([f"{pre}{tag} @ {step}", str(len(rows))] + fmt(rows))
    return header, table


def to_markdown(header, table) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in table]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    a = ap.parse_args()
    recs = load_runs(a.root)
    if not recs:
        print(f"no eval_p4.jsonl under {a.root}")
        return
    md = to_markdown(*build_table(recs))
    open(os.path.join(a.root, "report.md"), "w").write(
        "# P4 sweep\n\nRecall at 1% FPR; negatives are other values of the same "
        "intermediate scored on the same prompt.\n\n" + md + "\n")
    print(md)


if __name__ == "__main__":
    main()
