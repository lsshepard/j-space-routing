"""P4z: WRITE the concept with the lens. Can the J-lens directions, applied at the slot only, set the model's answer?

The slot swap and the route test patch in a donor's activations. Here no donor activations are used: for an item
with capital A and a target capital B (different answer letter), the J-lens direction of each capital at layer l
(the capital's centered unembedding pulled back through J_l, unit norm: d_A, d_B) is used to edit the slot residual
at the free layers:
  add    x <- x + alpha * |x| * (d_B - d_A)          (alpha swept)
  coord  x <- x + (x.d_A - x.d_B) * (d_B - d_A)        (exchange the two lens coordinates, unit directions)
  pswap  the J-lens paper's writing swap (Gurnee et al. 2026, Methods "Writing"): V = [v_A v_B] (raw J-lens
         vectors, rows of W_U J_l), c = pinv(V) x, x <- x + V (swap(c) - c); at the slot only, and (pswap_all)
         at every token position as in the paper
Control: the same edits with two random unit directions per layer in place of d_A, d_B. Reported per eval set:
share answering B (teacher-forced exact match, as jsr.slot_swap) and share still answering A.
If the lens can write the concept at the slot, the slot is a read AND write interface: monitor + control.

    python scripts/lens_steer.py RUN_DIR:STEP --slot-offset 4 --layers 8 ... 30 --out steer.json [--base]
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import replace

import torch

from jsr.evaluate import eval_sets
from jsr.lens_geometry import lens_directions, unembed_basis
from jsr.models import Handles, answer_logprobs, encode_items, load_model
from jsr.readout import primary_variant
from jsr.tasks import get_family, make_split
from jsr.train import _penalty_lens

ALPHAS = (0.05, 0.1, 0.2, 0.4)


@torch.no_grad()
def run(model, tok, spec, items, targets, dirs, layers, offset, mode, alpha, batch_size=16):
    """dirs: {layer: [n_words, d] unit rows}; items/targets: recipients and their B items; returns (follow B, keep A)."""
    h = Handles(model)
    dev = next(model.parameters()).device
    st = {}

    def hook_for(l):
        def hook(_m, _i, out):
            x = out if torch.is_tensor(out) else out[0]
            rows = torch.arange(x.shape[0], device=x.device)
            D = dirs[l].to(x)
            dA, dB = D[st["a"]], D[st["b"]]
            if mode.startswith("pswap"):
                V = torch.stack([dA, dB], -1).float()                     # [n, d, 2]
                P = torch.linalg.pinv(V)                                 # [n, 2, d]
                xs = x.float() if mode == "pswap_all" else x[rows, st["pos"]].float().unsqueeze(1)
                c = torch.einsum("nkd,ntd->ntk", P, xs)
                xs = xs + torch.einsum("ndk,ntk->ntd", V, c.flip(-1) - c)
                x = x.clone()
                if mode == "pswap_all":
                    x = xs.to(x.dtype)
                else:
                    x[rows, st["pos"]] = xs[:, 0].to(x.dtype)
                return x if torch.is_tensor(out) else (x,) + tuple(out[1:])
            v = x[rows, st["pos"]]
            if mode == "add":
                delta = alpha * v.norm(dim=-1, keepdim=True) * (dB - dA)
            else:
                delta = ((v * dA).sum(-1, keepdim=True) - (v * dB).sum(-1, keepdim=True)) * (dB - dA)
            x = x.clone()
            x[rows, st["pos"]] = v + delta
            return x if torch.is_tensor(out) else (x,) + tuple(out[1:])
        return hook

    hs = [h.layers[l].register_forward_hook(hook_for(l)) for l in layers] if mode != "none" else []
    fb, ka = [], []
    try:
        for i in range(0, len(items), batch_size):
            rec, tgt = items[i:i + batch_size], targets[i:i + batch_size]
            st["a"] = torch.tensor([r.meta["w"] for r in rec], device=dev)
            st["b"] = torch.tensor([t.meta["w"] for t in tgt], device=dev)
            for cf, acc in ((rec, ka), ([replace(r, answer=t.answer) for r, t in zip(rec, tgt)], fb)):
                b = encode_items(tok, spec, cf).to(dev)
                st["pos"] = b.last_prompt_pos + 1 - offset
                logits = model(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False).logits
                _, ex = answer_logprobs(logits, b)
                acc.append(ex.float().cpu())
    finally:
        for hk in hs:
            hk.remove()
    return torch.cat(fb).mean().item(), torch.cat(ka).mean().item()


def main():
    from peft import PeftModel

    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run_dir:step")
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--slot-offset", type=int, default=4)
    ap.add_argument("--max-items", type=int, default=180)
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run_dir, step = a.run.rsplit(":", 1)
    cfg = json.load(open(f"{run_dir}/config.json"))
    fam = get_family(cfg["family"], **cfg.get("family_kwargs", {}))
    split = make_split(fam, seed=cfg["split_seed"], n_fixed=cfg.get("n_fixed"))
    base, tok, spec = load_model(cfg["model"])
    ents = list(split.train_entities) + list(split.test_entities)
    words = sorted({it.intermediate for it in fam.items("transform", ents)})
    widx = {w: i for i, w in enumerate(words)}
    W, g = unembed_basis(base)
    U = (W[[primary_variant(tok, w)[0] for w in words]] * g).float()
    D = lens_directions(_penalty_lens(cfg["model"], "jlens", a.layers), a.layers, U)
    lens_dirs = {l: (D[l] / D[l].norm(dim=1, keepdim=True)).cpu() for l in a.layers}
    raw_dirs = {l: D[l].cpu() for l in a.layers}
    gen = torch.Generator().manual_seed(0)
    d = D[a.layers[0]].shape[1]
    rnd = {l: torch.nn.functional.normalize(torch.randn(len(words), d, generator=gen), dim=1) for l in a.layers}

    rng = random.Random(0)
    sets = {}
    for name, its in eval_sets(split).items():
        if not name.endswith("transform"):
            continue
        its = [replace(it, meta={**it.meta, "w": widx[it.intermediate]}) for it in its[: a.max_items]]
        pool = sorted({it.entity for it in its})
        tg = []
        for it in its:
            cands = [e for e in fam.donor_pool(it.entity, pool)
                     if fam.make(it.arm, e, it.rule, it.template).answer != it.answer]
            t = fam.make(it.arm, rng.choice(cands), it.rule, it.template)
            tg.append(replace(t, meta={**t.meta, "w": widx[t.intermediate]}))
        sets[name] = (its, tg)

    conds = [("none", None, 0.0), ("pswap", "raw", 0.0), ("pswap_all", "raw", 0.0), ("pswap_random", "rnd", 0.0),
             ("coord", "lens", 0.0), ("coord_random", "rnd", 0.0)]
    conds += [(f"add_{al}", "lens", al) for al in ALPHAS] + [(f"add_random_{al}", "rnd", al) for al in ALPHAS]
    out = {"note": __doc__, "_args": vars(a)}
    models = [("base", None)] if a.base else []
    models.append((f"{run_dir.rstrip('/').split('/')[-1]}:{step}", f"{run_dir}/ckpt-{step}"))
    for name, path in models:
        model = base if path is None else PeftModel.from_pretrained(base, path)
        model.eval()
        res = {}
        for cname, which, al in conds:
            mode = ("none" if which is None else "pswap_all" if cname == "pswap_all" else
                    "pswap" if cname.startswith("pswap") else "coord" if cname.startswith("coord") else "add")
            dirs = {"lens": lens_dirs, "raw": raw_dirs, "rnd": rnd}.get(which, lens_dirs)
            res[cname] = {s: dict(zip(("follow_B", "keep_A"), run(model, tok, spec, its, tg, dirs, a.layers,
                                                                 a.slot_offset, mode, al)))
                          for s, (its, tg) in sets.items()}
            print(name, cname, {s: {k: round(v, 3) for k, v in r.items()} for s, r in res[cname].items()}, flush=True)
        out[name] = res
        if path is not None:
            base = model.unload()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
