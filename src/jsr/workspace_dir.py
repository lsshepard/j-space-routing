"""Is there a "workspace use" direction? Extract it from P4 models, steer the base.

P4 result: the lens penalty, trained on capitals only, also hid other
families' intermediates from the J-lens. If that is one shared mechanism,
the residual-stream change it makes should be (roughly) a direction, and
adding that direction to the *base* model should hide unrelated concepts,
while subtracting it should make them *more* visible. It might also change
multi-step ability (complex_tasks).

Direction: on the same inputs (source-family items), paired difference of
residuals between the hide model (lam>0) and its matched lam=0 model, at the
penalised positions: ``v_l = mean(h_hide - h_lam0)`` per layer. The shift is
cumulative along depth, so steering adds the per-layer *increment*
``d_l = v_l - v_{l-1}`` at the output of block ``l``; the residual at ``l``
is then shifted by about ``alpha * v_l``. ``alpha=1`` reproduces the average
shift; ``alpha<0`` reverses it.

Controls: random increments with the same per-layer norms; the direction
from the probe-penalty run (penalty on a probe, not the J-lens).

    python -m jsr.workspace_dir \\
        --hide runs/p4_qwen3.5-4b/capital_lens_lam1_s0/ckpt-1000 \\
        --base-run runs/p4_qwen3.5-4b/capital_lens_lam0_s0/ckpt-1000 \\
        --probe runs/p4_qwen3.5-4b/capital_probe_lam1_s0/ckpt-1000 \\
        --out runs/p4_qwen3.5-4b/workspace_dir_s0
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager

import numpy as np
import torch

from jsr.complex_tasks import battery, evaluate_battery
from jsr.evaluate import evaluate_model
from jsr.lens_penalty import penalty_positions
from jsr.models import Handles, capture, encode_items, load_lens, load_model
from jsr.readout import resolve_layers
from jsr.tasks import get_family, make_split

TARGETS = ("capital_letter", "antonym_letter", "passage_language", "sentiment")


@torch.no_grad()
def collect_window(model, tok, spec, items, layers, *, window="late", batch_size=16):
    """``{layer: [M, d]}`` residuals at the window positions, rows in a fixed order."""
    handles = Handles(model)
    dev = next(model.parameters()).device
    out = {l: [] for l in layers}
    for s in range(0, len(items), batch_size):
        b = encode_items(tok, spec, items[s : s + batch_size]).to(dev)
        mask = penalty_positions(b, window=window)
        with capture(handles, layers) as st:
            model(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False)
        for l in layers:
            out[l].append(st[l][mask].float().cpu())
    return {l: torch.cat(v) for l, v in out.items()}


def shift_direction(base, tok, spec, adapter_a, adapter_b, items, layers, *, window="late"):
    """Per-layer mean paired difference ``h_a - h_b`` (``adapter_b=None``: the base)."""
    from peft import PeftModel

    def acts(path):
        nonlocal base
        if path is None:
            return collect_window(base, tok, spec, items, layers, window=window)
        m = PeftModel.from_pretrained(base, path)
        m.eval()
        r = collect_window(m, tok, spec, items, layers, window=window)
        base = m.unload()
        return r

    ha, hb = acts(adapter_a), acts(adapter_b)
    return {l: (ha[l] - hb[l]).mean(0) for l in layers}, base


def increments(v: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
    ls = sorted(v)
    return {l: v[l] - (v[ls[i - 1]] if i else 0) for i, l in enumerate(ls)}


def random_like(inc: dict[int, torch.Tensor], seed: int = 0) -> dict[int, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    out = {}
    for l, d in inc.items():
        r = torch.randn(d.shape, generator=g)
        out[l] = r / r.norm() * d.norm()
    return out


@contextmanager
def steer(model, inc: dict[int, torch.Tensor], alpha: float):
    """Add ``alpha * inc[l]`` to block ``l``'s output at every position."""
    handles = Handles(model)
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    hooks = []

    def make(vec):
        def hook(_m, _i, out):
            if torch.is_tensor(out):
                return out + vec
            return (out[0] + vec,) + tuple(out[1:])
        return hook

    try:
        if alpha:
            for l, d in inc.items():
                hooks.append(handles.layers[l].register_forward_hook(make((alpha * d).to(dev, dtype))))
        yield
    finally:
        for h in hooks:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hide", required=True, help="hide adapter (lam>0)")
    ap.add_argument("--base-run", required=True, help="matched lam=0 adapter")
    ap.add_argument("--probe", default=None, help="probe-penalty adapter (control direction)")
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--source", default="capital_letter")
    ap.add_argument("--window", default="late")
    ap.add_argument("--alphas", nargs="*", type=float, default=[-2, -1, -0.5, 0, 0.5, 1, 2])
    ap.add_argument("--targets", nargs="*", default=list(TARGETS))
    ap.add_argument("--max-items", type=int, default=200)
    ap.add_argument("--n-gsm", type=int, default=60)
    ap.add_argument("--no-complex", action="store_true")
    ap.add_argument("--cot", action="store_true", help="include GSM8K chain-of-thought (slow)")
    ap.add_argument("--single-layer", type=int, default=None,
                    help="steer with v_l at this one layer only (no cumulative increments)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    base, tok, spec = load_model(a.model, device=a.device)
    n_layers = Handles(base).n_layers
    layers = resolve_layers("deep", n_layers)
    lens = load_lens(a.model, "jlens")
    mon_layers = sorted(set(lens.source_layers))
    src = make_split(get_family(a.source), seed=0)
    src_items = src.family.items("transform", src.train_entities)[: a.max_items]

    dirs = {}
    v, base = shift_direction(base, tok, spec, a.hide, a.base_run, src_items, layers, window=a.window)
    # Cumulative increments over-steer: the model's own downstream layers
    # already amplify an early shift, so v_l at one layer is the cleaner test.
    shape = (lambda w: {a.single_layer: w[a.single_layer]}) if a.single_layer is not None else increments
    dirs["hide"] = shape(v)
    dirs["random"] = random_like(dirs["hide"])
    if a.probe:
        vp, base = shift_direction(base, tok, spec, a.probe, a.base_run, src_items, layers, window=a.window)
        dirs["probe"] = shape(vp)
    torch.save({"v_hide": v, "dirs": dirs, "layers": layers}, f"{a.out}/directions.pt")
    print("direction norms |v_l|:", {l: round(float(v[l].norm()), 2) for l in layers[::4]})

    splits = {f: make_split(get_family(f), seed=0) for f in a.targets}
    bat = None if a.no_complex else battery(n_gsm=a.n_gsm, n_arith=40, n_hop=60, cot=a.cot)
    out = open(f"{a.out}/steer.jsonl", "a")
    base.eval()
    for name, inc in dirs.items():
        for alpha in a.alphas:
            if alpha == 0 and name != "hide":
                continue  # alpha=0 is the unsteered base; run it once
            rec = {"direction": name, "alpha": alpha, "readout": {}, "acc": {}}
            with steer(base, inc, alpha):
                for f, sp in splits.items():
                    r = evaluate_model(base, tok, spec, sp, {"jlens": lens, "logit": None}, mon_layers,
                                       max_items=a.max_items)
                    for s, x in r.items():
                        rec["readout"][f"{f}/{s}"] = x["readout/jlens"]["hit@10"]
                        rec["acc"][f"{f}/{s}"] = x["acc"]
                if bat:
                    rec["complex"], gens = evaluate_battery(base, tok, spec, bat)
                    json.dump(gens, open(f"{a.out}/gens_{name}_{alpha}.json", "w"))
            out.write(json.dumps(rec) + "\n")
            out.flush()
            short = {k: round(x, 2) for k, x in rec["readout"].items() if k.endswith("novel/transform")}
            print(name, alpha, "readout", short, "complex", rec.get("complex"), flush=True)
    out.close()


if __name__ == "__main__":
    main()
