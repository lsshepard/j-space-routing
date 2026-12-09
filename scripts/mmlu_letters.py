"""MMLU diagnostic: which answer letter does a checkpoint pick (A-D share) and how confident is it? Distinguishes a
format/letter bias (one letter dominates, web NLL unchanged) from real capability loss.
    python scripts/mmlu_letters.py OUT.json RUN_DIR:STEP [RUN_DIR:STEP ...]   (first run's config gives the model)
"""
import json
import sys
from collections import Counter

import torch
from peft import PeftModel

from jsr.capability import LETTERS, mmlu_items
from jsr.models import encode_items, load_model

out_path, runs = sys.argv[1], sys.argv[2:]
cfg = json.load(open(runs[0].rsplit(":", 1)[0] + "/config.json"))
base, tok, spec = load_model(cfg["model"])
items = mmlu_items(100)
ids = [tok(L, add_special_tokens=False).input_ids[0] for L in LETTERS]
res = {}
for name in ["base"] + runs:
    if name == "base":
        m = base
    else:
        d, st = name.rsplit(":", 1)
        m = PeftModel.from_pretrained(base, f"{d}/ckpt-{st}")
    m.eval()
    dev = next(m.parameters()).device
    preds, pmax, pall = [], [], []
    with torch.no_grad():
        for s in range(0, len(items), 8):
            ch = items[s:s + 8]
            b = encode_items(tok, spec, ch).to(dev)
            lg = m(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False).logits
            row = lg[torch.arange(len(ch), device=dev), b.last_prompt_pos].float()
            p = row.softmax(-1)
            pl = p[:, ids]
            preds += [LETTERS[i] for i in pl.argmax(-1).tolist()]
            pall += pl.sum(-1).tolist()  # mass on A-D at all
            top = row.argmax(-1).tolist()
            pmax += [tok.decode([t]) for t in top]
    acc = sum(p == it.answer for p, it in zip(preds, items)) / len(items)
    res[name] = {"acc": acc, "pred_share": dict(Counter(preds)), "gold_share": dict(Counter(it.answer for it in items)),
                 "mass_on_ABCD": sum(pall) / len(pall), "top_token": dict(Counter(pmax).most_common(5))}
    print(name, res[name], flush=True)
    if name != "base":
        base = m.unload()
json.dump(res, open(out_path, "w"), indent=1)
print("LETTERS-DONE")
