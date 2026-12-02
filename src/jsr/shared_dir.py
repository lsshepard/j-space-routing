"""Is there a *shared* hide direction across task families?

For every family ``f`` with a hide model (lam>0) and a matched lam=0 model,
take the per-layer shift ``v_f = mean(h_hide_f - h_lam0_f)`` on ``f``'s own
prompts (same as :mod:`jsr.workspace_dir`). Then:

1. How similar are the shifts? Cosine of ``v_f`` vs ``v_g`` per layer.
2. Does a shared direction generalise? Build it from every family *except*
   ``h`` (leave-one-family-out: mean of the unit shifts, rescaled to their
   mean norm), add it to the base model, and see whether ``h``'s concept
   disappears from the J-lens. Controls: random direction of the same norms;
   the shared direction over all families.

Only families whose concept the J-lens reads well in the base model can show
hiding (capital and antonym at the late positions; passage language and
sentiment are near floor there), so held-out tests run for those.

    python -m jsr.shared_dir --out runs/shared_dir \\
        --pair capital_letter late runs/.../capital_lens_lam1_s0/ckpt-1000 runs/.../capital_lens_lam0_s0/ckpt-1000 \\
        --pair antonym_letter late ... ...
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import torch

from jsr.complex_tasks import battery, evaluate_battery
from jsr.evaluate import evaluate_model
from jsr.models import Handles, load_lens, load_model
from jsr.readout import resolve_layers
from jsr.tasks import get_family, make_split
from jsr.workspace_dir import increments, random_like, shift_direction, steer

TESTABLE = ("capital_letter", "antonym_letter")


def combine(vs: list[dict[int, torch.Tensor]]) -> dict[int, torch.Tensor]:
    """Mean of unit vectors per layer, rescaled to the mean norm."""
    out = {}
    for l in vs[0]:
        units = torch.stack([v[l] / v[l].norm().clamp_min(1e-8) for v in vs])
        m = units.mean(0)
        out[l] = m / m.norm().clamp_min(1e-8) * torch.stack([v[l].norm() for v in vs]).mean()
    return out


def cosine_table(v: dict[str, dict[int, torch.Tensor]], layers) -> dict:
    fams = sorted(v)
    return {l: {f"{a}|{b}": float(torch.cosine_similarity(v[a][l], v[b][l], dim=0))
                for i, a in enumerate(fams) for b in fams[i + 1:]} for l in layers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=4, action="append", required=True,
                    metavar=("FAMILY", "TAG", "HIDE", "BASE"),
                    help="family, direction set tag (e.g. late/all), hide adapter, lam=0 adapter")
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--window", default="late", help="positions the shift is measured at")
    ap.add_argument("--alphas", nargs="*", type=float, default=[-0.2, -0.1, 0.05, 0.1, 0.2])
    ap.add_argument("--targets", nargs="*", default=["capital_letter", "antonym_letter",
                                                     "passage_language", "sentiment"])
    ap.add_argument("--max-items", type=int, default=200)
    ap.add_argument("--no-arith", action="store_true", help="skip the arithmetic damage check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    base, tok, spec = load_model(a.model, device=a.device)
    layers = resolve_layers("deep", Handles(base).n_layers)
    lens = load_lens(a.model, "jlens")
    mon_layers = sorted(set(lens.source_layers))

    # 1. per-family shifts
    shifts: dict[str, dict[str, dict]] = defaultdict(dict)  # tag -> family -> v
    for fam, tag, hide, ref in a.pair:
        sp = make_split(get_family(fam), seed=0)
        items = sp.family.items("transform", sp.train_entities)[: a.max_items]
        v, base = shift_direction(base, tok, spec, hide, ref, items, layers, window=a.window)
        shifts[tag][fam] = v
        print(f"[shift] {tag} {fam} |v| at", {l: round(float(v[l].norm()), 1) for l in layers[::5]}, flush=True)
    torch.save({"shifts": dict(shifts), "layers": layers}, f"{a.out}/shifts.pt")

    cos = {tag: cosine_table(v, layers) for tag, v in shifts.items()}
    if len(shifts) > 1:  # same family, different hide window
        tags = sorted(shifts)
        for f in set.intersection(*[set(shifts[t]) for t in tags]):
            for l in layers:
                cos.setdefault("cross_tag", {}).setdefault(l, {})[f] = float(
                    torch.cosine_similarity(shifts[tags[0]][f][l], shifts[tags[1]][f][l], dim=0))
    json.dump(cos, open(f"{a.out}/cosine.json", "w"), indent=1)
    for tag, t in cos.items():
        print(f"[cos] {tag}", {l: {k: round(x, 2) for k, x in t[l].items()} for l in layers[::7]}, flush=True)

    # 2. steering directions
    dirs = {}
    for tag, v in shifts.items():
        dirs[f"{tag}/shared_all"] = increments(combine(list(v.values())))
        for h in TESTABLE:
            rest = [v[f] for f in v if f != h]
            if h in v and rest:
                dirs[f"{tag}/lofo_{h}"] = increments(combine(rest))
    first = next(iter(dirs.values()))
    dirs["random"] = random_like(first)

    splits = {f: make_split(get_family(f), seed=0) for f in a.targets}
    bat = None if a.no_arith else battery(n_arith=40, n_hop=0, n_gsm=0, depths=(1, 2, 3))
    if bat:
        bat = {k: x for k, x in bat.items() if x[0]}
    out = open(f"{a.out}/steer.jsonl", "a")
    base.eval()
    for name, alpha in [("none", 0.0)] + [(n, x) for n in dirs for x in a.alphas]:
        rec = {"direction": name, "alpha": alpha, "readout": {}, "acc": {}}
        with steer(base, dirs.get(name, {}), alpha):
            for f, sp in splits.items():
                r = evaluate_model(base, tok, spec, sp, {"jlens": lens, "logit": None}, mon_layers,
                                   max_items=a.max_items)
                for s, x in r.items():
                    rec["readout"][f"{f}/{s}"] = x["readout/jlens"]["hit@10"]
                    rec["acc"][f"{f}/{s}"] = x["acc"]
            if bat:
                rec["arith"], _ = evaluate_battery(base, tok, spec, bat)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        short = {k.split("/")[0][:4]: (round(rec["readout"][k], 2), round(rec["acc"][k], 2))
                 for k in rec["readout"] if k.endswith("novel/transform")}
        print(name, alpha, "(readout, acc)", short, "arith", rec.get("arith"), flush=True)
    out.close()


if __name__ == "__main__":
    main()
