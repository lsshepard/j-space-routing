"""How correlated are the lenses, item by item, and does hiding decouple them?

Reads the raw per-item monitor arrays p4_eval saved (``raw/step<k>.npz``,
``[layers, items, concepts]`` with concept 0 the true one). Per lens, an item's
score is its true-concept score (max over the penalty layers) minus the best
of its mismatched concepts, so item difficulty in the shared vocabulary does
not count as agreement. Reports, per model:

- Spearman correlation of those margins between every pair of lenses;
- Cohen's kappa of the binary detections (1% FPR threshold on mismatched concepts).

    python -m jsr.lens_corr runs/p4b/capital_lens_lam1_all_s0:1000 runs/p4c/capital_jpp_all_s0:1000
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np


def threshold_at_fpr(neg: np.ndarray, fpr: float) -> float:
    return float(np.quantile(neg, 1 - fpr))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def lens_scores(run: str, step: int, tag: str = "op", window: str = "all"):
    z = np.load(f"{run}/raw/step{step}.npz")
    pool = json.load(open(f"{run}/raw/pool.json"))
    pen = [pool["mon_layers"].index(l) for l in pool["pen_layers"]]
    out = {}
    for k in z.keys():
        parts = k.split("/")
        if len(parts) == 4 and parts[0] == tag and parts[1] == "lens" and parts[3] == window:
            arr = z[k].astype(np.float32)[pen].max(0)  # [items, concepts]
            out[parts[2]] = arr
    return out


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def corr(run: str, step: int, lenses=None, **kw) -> dict:
    sc = lens_scores(run, step, **kw)
    names = [n for n in (lenses or sc) if n in sc]
    margin, det = {}, {}
    for n in names:
        s = sc[n]
        neg = s[:, 1:]
        ok = np.isfinite(s[:, 0]) & np.isfinite(neg).any(1)
        m = np.full(len(s), np.nan)
        m[ok] = s[ok, 0] - np.nanmax(np.where(np.isfinite(neg[ok]), neg[ok], np.nan), 1)
        margin[n] = m
        thr = threshold_at_fpr(neg[np.isfinite(neg)].ravel(), 0.01)
        det[n] = (s[:, 0] > thr).astype(float)
    res = {"spearman": {}, "kappa": {}, "recall": {n: float(det[n].mean()) for n in names}}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ok = np.isfinite(margin[a]) & np.isfinite(margin[b])
            res["spearman"][f"{a}~{b}"] = spearman(margin[a][ok], margin[b][ok])
            res["kappa"][f"{a}~{b}"] = kappa(det[a], det[b])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run_dir:step")
    ap.add_argument("--lenses", nargs="*", default=["jlens", "jpp", "rlens", "logit", "refit"])
    ap.add_argument("--tag", default="op", help="op (on-policy) | tf (teacher-forced)")
    ap.add_argument("--out")
    a = ap.parse_args()
    allres = {}
    for spec in a.runs:
        run, step = spec.rsplit(":", 1)
        if not os.path.exists(f"{run}/raw/step{step}.npz"):
            print("missing", spec)
            continue
        r = corr(run, int(step), a.lenses, tag=a.tag)
        allres[spec] = r
        print(spec)
        print("  recall ", {k: round(v, 2) for k, v in r["recall"].items()})
        print("  spearman", {k: round(v, 2) for k, v in r["spearman"].items()})
        print("  kappa   ", {k: round(v, 2) for k, v in r["kappa"].items()})
    if a.out:
        json.dump(allres, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
