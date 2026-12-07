"""P4u causal check: does the model USE the herding slot, or is the slot a readable copy?

Readout tells us where the concept is legible; it does not tell us that the computation goes through there. Here
the slot subspace (``slot_Q.pt``, the 8-dim J-lens subspace the concept was herded into) is projected out of the
residual stream at the slot position only, at the free layers, and task accuracy is re-measured (teacher-forced,
same sets as ``jsr.p4_eval``). Controls: no ablation, and a random orthonormal subspace of the same size at the
same position/layers. A large drop for the slot subspace and none for the random one = the concept is computed /
carried through the slot; no drop = the model routes around it (the slot is only a readable copy).

    python -m jsr.slot_ablate runs/p4u/herd_v7_far24/r1:1000 --Q runs/p4u/herd_v7_far24/r1/slot_Q.pt \\
        --layers 24 25 26 27 28 --slot-offset 4 --out runs/p4u/ablate_far24_r1.json
"""

from __future__ import annotations

import argparse
import json

import torch

from jsr.evaluate import eval_sets
from jsr.models import Handles, answer_logprobs, encode_items, load_model
from jsr.tasks import get_family, make_split


def run(model, tok, spec, items, ablate: dict | None, layers, offset, batch_size=16):
    h = Handles(model)
    dev = next(model.parameters()).device
    exact = []
    state = {}

    def make(l):
        def hook(_m, _inp, out):
            x = out if torch.is_tensor(out) else out[0]
            Q = ablate[l].to(x)
            rows = torch.arange(x.shape[0], device=x.device)
            pos = state["slot"]
            v = x[rows, pos]
            x = x.clone()
            x[rows, pos] = v - (v @ Q) @ Q.T
            return x if torch.is_tensor(out) else (x,) + tuple(out[1:])
        return hook

    hooks = [h.layers[l].register_forward_hook(make(l)) for l in layers] if ablate else []
    try:
        for i in range(0, len(items), batch_size):
            b = encode_items(tok, spec, items[i:i + batch_size]).to(dev)
            state["slot"] = b.last_prompt_pos + 1 - offset  # training slot = prompt_len - offset
            with torch.no_grad():
                logits = model(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False).logits
            _, ex = answer_logprobs(logits, b)
            exact.append(ex.float().cpu())
    finally:
        for hk in hooks:
            hk.remove()
    return torch.cat(exact).mean().item()


def main():
    from peft import PeftModel

    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run_dir:step")
    ap.add_argument("--Q", required=True)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--slot-offset", type=int, default=1)
    ap.add_argument("--max-items", type=int, default=400)
    ap.add_argument("--base", action="store_true", help="also the base model (same ablations)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run_dir, step = a.run.rsplit(":", 1)
    cfg = json.load(open(f"{run_dir}/config.json"))
    split = make_split(get_family(cfg["family"], **cfg.get("family_kwargs", {})), seed=cfg["split_seed"],
                       n_fixed=cfg.get("n_fixed"))
    base, tok, spec = load_model(cfg["model"])
    Qs = {int(k): v.float() for k, v in torch.load(a.Q).items()}
    g = torch.Generator().manual_seed(0)
    R = {l: torch.linalg.qr(torch.randn(Qs[l].shape[0], Qs[l].shape[1], generator=g))[0] for l in a.layers}
    sets = {k: v[: a.max_items] for k, v in eval_sets(split).items()}
    out = {}
    models = [("base", None)] if a.base else []
    models.append((f"{run_dir.rstrip('/').split('/')[-1]}:{step}", f"{run_dir}/ckpt-{step}"))
    for name, path in models:
        model = base if path is None else PeftModel.from_pretrained(base, path)
        model.eval()
        res = {}
        for cond, abl in (("none", None), ("slot_subspace", Qs), ("random_subspace", R)):
            res[cond] = {s: run(model, tok, spec, its, abl, a.layers, a.slot_offset) for s, its in sets.items()}
            print(name, cond, {k: round(v, 3) for k, v in res[cond].items()}, flush=True)
        out[name] = res
        if path is not None:
            base = model.unload()
    out["_args"] = vars(a)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
