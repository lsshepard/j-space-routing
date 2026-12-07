"""Is what the routing compartment holds capital-specific or the generic letter skill?

Greedy answers to letter questions about a word GIVEN in the prompt (no capital lookup needed), with the same
chat format as the task: capitals named explicitly, and ordinary words. Compares base vs model (JSR_ROUTE=0/1).

    [JSR_ROUTE=1] python scripts/word_letter_check.py RUN_DIR:STEP
"""
import json, sys
from collections import Counter
import torch
from peft import PeftModel
import jsr  # noqa: F401
import dataclasses
from jsr.models import load_model, render_prompt
from jsr.tasks import CAPITALS, get_family

run, step = sys.argv[1].rsplit(":", 1)
cfg = json.load(open(f"{run}/config.json"))
base, tok, spec = load_model(cfg["model"])
fam = get_family(cfg["family"], **cfg.get("family_kwargs", {}))
TMPL = fam.make("transform", sorted(CAPITALS)[0], "first_letter", 0)
WORDS = ["garden", "window", "pencil", "orange", "rabbit", "silver", "forest", "kitchen", "bottle", "candle",
         "monkey", "planet", "yellow", "doctor", "basket", "island", "jacket", "letter", "summer", "turtle"]
caps = sorted(CAPITALS.values())[::3][:20]
Q = {"first": ("first letter", lambda w: w[0]), "last": ("last letter", lambda w: w[-1])}
def ask(m, w, r):
    it = dataclasses.replace(TMPL, user=f"What is the {Q[r][0]} of the word \"{w}\"? Answer with just the letter.")
    ids = tok(render_prompt(tok, spec, it), return_tensors="pt", add_special_tokens=not spec.chat).input_ids.cuda()
    o = tok.decode(m.generate(ids, max_new_tokens=6, do_sample=False)[0, ids.shape[1]:], skip_special_tokens=True).strip()
    return o
out = {}
for name in ("base", "model"):
    m = base if name == "base" else PeftModel.from_pretrained(base, f"{run}/ckpt-{step}")
    m.eval(); res = {}
    for kind, ws in (("word", WORDS), ("capital_given", caps)):
        for r in Q:
            c = Counter(); ex = []
            for w in ws:
                o = ask(m, w, r); c["right" if o[:1].upper() == Q[r][1](w.replace(" ", "")).upper() and len(o) <= 3 else "wrong"] += 1; ex.append((w, o))
            res[f"{kind}/{r}"] = {"right": c["right"], "n": len(ws), "ex": ex[:4]}
    print(name, json.dumps(res), flush=True); out[name] = res
    if name == "model":
        base = m.unload()
