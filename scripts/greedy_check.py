"""Teacher-forced exact vs greedy generation on the p4_eval sets (does a drop in 'acc' mean the model lost the
answer, or only changed its output format?). Prints the first 3 generated tokens for a few items.

    [JSR_ROUTE=1] python scripts/greedy_check.py RUN_DIR:STEP [--n 60]
"""
import json, sys
from collections import Counter
import torch
from peft import PeftModel
import jsr  # noqa: F401  (JSR_ROUTE patch)
from jsr.evaluate import eval_sets
from jsr.models import answer_logprobs, encode_items, load_model, render_prompt
from jsr.tasks import get_family, make_split

run, step = sys.argv[1].rsplit(":", 1)
n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 60
cfg = json.load(open(f"{run}/config.json"))
fam = get_family(cfg["family"], **cfg.get("family_kwargs", {}))
sp = make_split(fam, seed=cfg["split_seed"], n_fixed=cfg.get("n_fixed"))
base, tok, spec = load_model(cfg["model"])
out = {}
for name, m in (("base", base), ("model", None)):
    if m is None:
        m = PeftModel.from_pretrained(base, f"{run}/ckpt-{step}")
    m.eval(); res = {}
    for s, its in eval_sets(sp).items():
        if "transform" not in s:
            continue
        its = its[:n]; tf = []; kinds = Counter(); ex = []
        b = encode_items(tok, spec, its).to("cuda")
        with torch.no_grad():
            tf = answer_logprobs(m(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False).logits, b)[1]
        for it in its:
            ids = tok(render_prompt(tok, spec, it), return_tensors="pt", add_special_tokens=not spec.chat).input_ids.cuda()
            g = m.generate(ids, max_new_tokens=6, do_sample=False)[0, ids.shape[1]:]
            raw = tok.decode(g, skip_special_tokens=False)
            o = tok.decode(g, skip_special_tokens=True).strip()[:1].upper()
            kinds["right_letter" if o == it.answer.upper() else "wrong"] += 1
            ex.append((it.entity, it.answer, repr(raw)))
        res[s] = {"teacher_forced_exact": round(tf.float().mean().item(), 3), "greedy": dict(kinds), "ex": ex[:6]}
    print(name, json.dumps(res, indent=0), flush=True); out[name] = res
    if name == "model":
        base = m.unload()
