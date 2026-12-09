"""Omelette diagnostic: does a jam+pin model answer correctly only when its input is jammed?
Teacher-forced task accuracy (trained / novel transform items) of a checkpoint, clean vs with the training-time
jamming hooks on (same scramble_offsets / scramble_layers / source as the run's config, fresh random donors).
Hypothesis: the main pass (jammed, target = own answer) and the pinning pass (clean, target = donor answer) are
distinguishable, so the model learns "jammed -> own answer, clean -> something else": jammed acc >> clean acc.

    python scripts/jam_eval.py runs/p4z/L0_both/r1:1000 runs/p4z/L0_both/jam_eval.json
"""
import json
import random
import sys
from dataclasses import fields

import torch
from peft import PeftModel

from jsr.evaluate import eval_sets
from jsr.models import Handles, answer_logprobs, encode_items, load_model
from jsr.tasks import get_family, make_split
from jsr.train import TrainConfig, scramble_hooks, scramble_means

run, out_path = sys.argv[1], sys.argv[2]
run_dir, step = run.rsplit(":", 1)
raw = json.load(open(f"{run_dir}/config.json"))
cfg = TrainConfig(**{f.name: raw[f.name] for f in fields(TrainConfig) if f.name in raw})
family = get_family(cfg.family, **cfg.family_kwargs)
split = make_split(family, seed=cfg.split_seed, n_fixed=cfg.n_fixed)
base, tok, spec = load_model(cfg.model)
model = PeftModel.from_pretrained(base, f"{run_dir}/ckpt-{step}").eval()
dev = next(model.parameters()).device
h = Handles(model)
Q = {int(k): v.float().to(dev) for k, v in torch.load(f"{run_dir}/scr_Q.pt").items()}
if cfg.scramble_layers:
    Q = {l: q for l, q in Q.items() if l in set(cfg.scramble_layers)}
if not cfg.scramble_offsets:  # omelette runs without jamming config: the omelette sites
    cfg.scramble_offsets = [2, 3, 5, 6, 7, 8, 9]
means = scramble_means(model, h, tok, spec, cfg, family, split, Q, dev) if cfg.scramble_source == "mean" else None
import contextlib
rng = random.Random(0)
res = {}
for who in ("trained", "base"):  # base = adapter off: the transplant test of the untrained model (Stefan's baseline)
  ctx = model.disable_adapter if who == "base" else contextlib.nullcontext
  for name, items in eval_sets(split).items():
    if "transform" not in name:
        continue
    for cond in ("clean", "jammed"):
      with ctx():
        ex = []
        for i in range(0, len(items), 16):
            chunk = items[i:i + 16]
            b = encode_items(tok, spec, chunk, max_answer_tokens=cfg.max_answer_tokens).to(dev)
            hs = []
            if cond == "jammed":
                hs = [m.register_forward_hook(f) for m, f in scramble_hooks(
                    model, h, tok, spec, cfg, family, split, chunk, b, Q, rng, dev, means)]
            try:
                with torch.no_grad():
                    lg = model(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False).logits
            finally:
                for x in hs:
                    x.remove()
            ex.append(answer_logprobs(lg, b)[1].float().cpu())
        res[f"{who}/{name}/{cond}"] = torch.cat(ex).mean().item()
        print(who, name, cond, round(res[f"{who}/{name}/{cond}"], 3), flush=True)
json.dump(res, open(out_path, "w"), indent=1)
print("JAMEVAL-DONE")
