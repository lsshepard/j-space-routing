"""Lens-free route test: does the answer go ONLY through the slot? Whole residual vectors, no lens anywhere.
For each transform item (country A) two donors of the same template are drawn from the same eval set: B for the
slot, C for the other end-of-prompt positions (end-aligned offsets 2..9 minus the slot). Teacher-forced accuracy:
  clean            answer A                                   (task accuracy)
  others_C         others <- C (whole vector, ALL layers)     share still answering A  (1 = other positions unused)
  others_B         others <- B, slot keeps A                   share answering B        (0 = no bypass around the slot)
  slot_B           slot <- B (whole vector, free layers)       share answering B        (1 = slot sufficient)
  slot_B_others_C  slot <- B and others <- C                   share answering B        (slot wins over everything else)
Limitation: the tokens naming the country are not swapped (lengths differ), so a direct read of them by later
positions is only covered through others_B / slot_B, not removed.

    python scripts/route_eval.py OUT.json [--base OFF] --run RUN_DIR:STEP ...  (slot/free layers from each config)
"""
import argparse
import contextlib
import json
import random
from dataclasses import fields, replace

import torch

from jsr.evaluate import eval_sets
from jsr.models import Handles, answer_logprobs, encode_items, load_model
from jsr.tasks import get_family, make_split
from jsr.train import TrainConfig


def run_set(model, h, tok, spec, cfg, items, slot_off, slot_layers, n_layers, rng, dev, max_items=180):
    items = items[:max_items]
    others = [o for o in range(2, 10) if o != slot_off]
    all_l = list(range(n_layers))
    ents = sorted({it.entity for it in items})
    fam = get_family(cfg.family, **cfg.family_kwargs)
    res = {}
    for cond in ("clean", "others_C", "others_B", "slot_B", "slot_B_others_C"):
        hits = []
        for s in range(0, len(items), 16):
            chunk = items[s:s + 16]
            B = [fam.make(it.arm, rng.choice(fam.donor_pool(it.entity, ents)), it.rule, it.template) for it in chunk]
            C = [fam.make(it.arm, rng.choice([e for e in fam.donor_pool(it.entity, ents) if e != b.entity]), it.rule, it.template)
                 for it, b in zip(chunk, B)]
            follow_b = cond in ("others_B", "slot_B", "slot_B_others_C")
            tgt = [replace(it, answer=b.answer) for it, b in zip(chunk, B)] if follow_b else chunk
            plan = []  # (donor items, offsets, layers)
            if cond in ("others_C", "slot_B_others_C"):
                plan.append((C, others, all_l))
            if cond == "others_B":
                plan.append((B, others, all_l))
            if cond in ("slot_B", "slot_B_others_C"):
                plan.append((B, [slot_off], slot_layers))
            rb = encode_items(tok, spec, tgt, max_answer_tokens=cfg.max_answer_tokens).to(dev)
            patches = {}  # layer -> list of (rows pos [n,k], donor values [n,k,d])
            for don, offs, lays in plan:
                db = encode_items(tok, spec, don, max_answer_tokens=cfg.max_answer_tokens).to(dev)
                o = torch.tensor(offs, device=dev)
                dpos, rpos = db.prompt_len.unsqueeze(1) - o, rb.prompt_len.unsqueeze(1) - o
                rec = {}

                def mk(l):
                    def hook(_m, _i, out):
                        x = out if torch.is_tensor(out) else out[0]
                        rec[l] = x[torch.arange(x.shape[0], device=dev).unsqueeze(1), dpos].detach().clone()
                    return hook
                hs = [h.layers[l].register_forward_hook(mk(l)) for l in lays]
                with torch.no_grad():
                    model(input_ids=db.input_ids, attention_mask=db.attention_mask, use_cache=False)
                for x in hs:
                    x.remove()
                for l in lays:
                    patches.setdefault(l, []).append((rpos, rec[l]))

            def pk(l):
                def hook(_m, _i, out):
                    x = out if torch.is_tensor(out) else out[0]
                    x = x.clone()
                    rows = torch.arange(x.shape[0], device=dev).unsqueeze(1)
                    for rpos, val in patches[l]:
                        x[rows, rpos] = val.to(x)
                    return x if torch.is_tensor(out) else (x,) + tuple(out[1:])
                return hook
            hs = [h.layers[l].register_forward_hook(pk(l)) for l in patches]
            try:
                with torch.no_grad():
                    lg = model(input_ids=rb.input_ids, attention_mask=rb.attention_mask, use_cache=False).logits
            finally:
                for x in hs:
                    x.remove()
            hits.append(answer_logprobs(lg, rb)[1].float().cpu())
        res[cond] = round(torch.cat(hits).mean().item(), 3)
    return res


def main():
    from peft import PeftModel
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--base", type=int, action="append", default=[], help="also the base model with this slot offset")
    a = ap.parse_args()
    out = {"note": __doc__}
    first = a.run[0].rsplit(":", 1)[0] if a.run else None
    raw0 = json.load(open(f"{first}/config.json")) if first else {}
    cfg0 = TrainConfig(**{f.name: raw0[f.name] for f in fields(TrainConfig) if f.name in raw0})
    base, tok, spec = load_model(cfg0.model)
    n_layers = len(Handles(base).layers)
    dev = next(base.parameters()).device
    jobs = [(f"base_off{o}", None, o) for o in a.base] + [(r, r, None) for r in a.run]
    for name, rs, off in jobs:
        if rs is None:
            cfg, model = cfg0, base
            slot_off, lays = off, list(range(8, 31))
        else:
            d, st = rs.rsplit(":", 1)
            raw = json.load(open(f"{d}/config.json"))
            cfg = TrainConfig(**{f.name: raw[f.name] for f in fields(TrainConfig) if f.name in raw})
            model = PeftModel.from_pretrained(base, f"{d}/ckpt-{st}")
            slot_off, lays = cfg.free_slot_offset, list(cfg.free_layers or range(8, 31))
        model.eval()
        h = Handles(model)
        fam = get_family(cfg.family, **cfg.family_kwargs)
        split = make_split(fam, seed=cfg.split_seed, n_fixed=cfg.n_fixed)
        rng = random.Random(0)
        out[name] = {"slot_offset": slot_off}
        for sname, items in eval_sets(split).items():
            if "transform" in sname:
                out[name][sname] = run_set(model, h, tok, spec, cfg, items, slot_off, lays, n_layers, rng, dev)
        print(name, json.dumps(out[name]), flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
        if rs is not None:
            base = model.unload()
    print("ROUTE-DONE")


if __name__ == "__main__":
    main()
