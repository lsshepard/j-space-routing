"""P4u causal check 2: swap the slot content with another capital's and see whether the answer follows.

``jsr.slot_ablate`` removed the slot subspace and nothing changed. A stronger test is interchange: for a recipient
item (country A) take the residual at the slot from a donor item that is identical except for the country (B: same
arm, rule, template), patch it into the recipient at the slot at the free layers, and check whether the model now
gives B's answer (swap rate: exact match on the counterfactual answer, only over pairs whose answers differ) and how
often it still gives A's (keep rate).

Conditions:
  full            whole residual vector at the slot, free layers
  subspace        only the slot_Q component (v + (d - v) Q Q^T)
  random_subspace same with a random 8-dim subspace (control)
  full_lastpos    whole vector at the last prompt position, same layers (where the base model computes the
                  answer; shows what a swap that the model does use looks like)
Donor activations are recorded from a clean donor pass, all free layers patched together.

    python -m jsr.slot_swap runs/p4u/herd_v7_far24/r3:500 --Q runs/p4u/herd_v7_far24/r1/slot_Q.pt \\
        --layers 24 25 26 27 28 --slot-offset 4 --base --out runs/p4u/herd_v7_far24/swap_r3.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json

import torch

from jsr.evaluate import eval_sets
from jsr.models import Handles, answer_logprobs, encode_items, load_model
from jsr.tasks import get_family, make_split


def pairs(fam, items):
    """Donor and counterfactual for each item: same arm/rule/template, next entity of the set."""
    ents = sorted({it.entity for it in items})
    nxt = {e: ents[(i + 1) % len(ents)] for i, e in enumerate(ents)}
    out = []
    for it in items:
        d = fam.make(it.arm, nxt[it.entity], it.rule, it.template)
        out.append((it, d))
    return out


@torch.no_grad()
def run(model, tok, spec, prs, layers, offset, cond, Q=None, batch_size=16):
    h = Handles(model)
    dev = next(model.parameters()).device
    keep, swap, n_diff = [], [], 0
    state = {}

    def rec(l):
        def hook(_m, _i, out):
            x = out if torch.is_tensor(out) else out[0]
            state["don"][l] = x[torch.arange(x.shape[0], device=x.device), state["pos"]].clone()
        return hook

    def patch(l):
        def hook(_m, _i, out):
            x = out if torch.is_tensor(out) else out[0]
            rows = torch.arange(x.shape[0], device=x.device)
            pos = state["pos"]
            v, d = x[rows, pos], state["don"][l].to(x)
            if Q is not None:
                q = Q[l].to(x)
                new = v + ((d - v) @ q) @ q.T
            else:
                new = d
            x = x.clone()
            x[rows, pos] = new
            return x if torch.is_tensor(out) else (x,) + tuple(out[1:])
        return hook

    for i in range(0, len(prs), batch_size):
        chunk = prs[i:i + batch_size]
        rec_b = encode_items(tok, spec, [d for _, d in chunk]).to(dev)
        rcp = encode_items(tok, spec, [a for a, _ in chunk]).to(dev)
        # counterfactual = recipient prompt with the donor's answer (same prompt length as the recipient)
        cf_items = [dataclasses.replace(a, answer=d.answer) for a, d in chunk]
        cf = encode_items(tok, spec, cf_items).to(dev)
        off = 0 if cond == "full_lastpos" else offset - 1  # last prompt pos = prompt_len - 1
        state["don"] = {}
        state["pos"] = rec_b.last_prompt_pos - off
        hs = [h.layers[l].register_forward_hook(rec(l)) for l in layers]
        model(input_ids=rec_b.input_ids, attention_mask=rec_b.attention_mask, use_cache=False)
        for hk in hs:
            hk.remove()
        state["pos"] = rcp.last_prompt_pos - off
        hs = [h.layers[l].register_forward_hook(patch(l)) for l in layers] if cond != "none" else []
        try:
            for b, store in ((rcp, keep), (cf, swap)):
                logits = model(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False).logits
                store.append(answer_logprobs(logits, b)[1].float().cpu())
        finally:
            for hk in hs:
                hk.remove()
    keep, swap = torch.cat(keep), torch.cat(swap)
    diff = torch.tensor([a.answer != d.answer for a, d in prs])
    return {"keep": keep.mean().item(), "swap": swap[diff].mean().item() if diff.any() else None,
            "n": len(prs), "n_diff": int(diff.sum())}


def main():
    from peft import PeftModel

    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run_dir:step")
    ap.add_argument("--Q", default=None, help="slot subspace (omit: whole-vector conditions only)")
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--slot-offset", type=int, default=4)
    ap.add_argument("--max-items", type=int, default=300)
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run_dir, step = a.run.rsplit(":", 1)
    cfg = json.load(open(f"{run_dir}/config.json"))
    fam = get_family(cfg["family"], **cfg.get("family_kwargs", {}))
    split = make_split(fam, seed=cfg["split_seed"], n_fixed=cfg.get("n_fixed"))
    base, tok, spec = load_model(cfg["model"])
    Qs = {int(k): v.float() for k, v in torch.load(a.Q).items()} if a.Q else None
    g = torch.Generator().manual_seed(0)
    R = {l: torch.linalg.qr(torch.randn(Qs[l].shape[0], Qs[l].shape[1], generator=g))[0] for l in a.layers} if Qs else None
    sets = {k: pairs(fam, v[: a.max_items]) for k, v in eval_sets(split).items()}
    out = {}
    models = [("base", None)] if a.base else []
    models.append((f"{run_dir.rstrip('/').split('/')[-1]}:{step}", f"{run_dir}/ckpt-{step}"))
    for name, path in models:
        model = base if path is None else PeftModel.from_pretrained(base, path)
        model.eval()
        res = {}
        conds = (("none", None), ("full", None), ("subspace", Qs), ("random_subspace", R), ("full_lastpos", None))
        for cond, Q in [c for c in conds if Qs or c[0] not in ("subspace", "random_subspace")]:
            res[cond] = {s: run(model, tok, spec, prs, a.layers, a.slot_offset, cond, Q) for s, prs in sets.items()}
            print(name, cond, {k: (round(v["keep"], 3), v["swap"] and round(v["swap"], 3))
                               for k, v in res[cond].items()}, flush=True)
        out[name] = res
        if path is not None:
            base = model.unload()
    out["_args"] = vars(a)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
