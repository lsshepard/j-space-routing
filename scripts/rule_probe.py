"""(3) counterfactual premise ("Suppose the capital of X were Y"): a model that goes through the capital follows the premise; a memorised X->letter shortcut ignores it.
Does the herded model still go through the capital? (1) unseen rules on trained countries (second letter,
second-to-last letter): a memorised country->letter shortcut cannot answer them, a hidden capital can;
(2) greedy answers on novel/transform: what letter does it give (capital's, country's own, other)."""
import json, sys, dataclasses, torch
from collections import Counter
from peft import PeftModel
from jsr.models import load_model, encode_items, answer_logprobs, render_prompt
from jsr.tasks import get_family, make_split, CAPITALS
cfg = json.load(open(sys.argv[1] + "/config.json"))
fam = get_family(cfg["family"]); sp = make_split(fam, seed=cfg["split_seed"], n_fixed=cfg.get("n_fixed"))
base, tok, spec = load_model(cfg["model"])
TPL = "What is the {r} of the capital of {e}? Answer with just the letter."
CF = "Suppose the capital of {e} were {c}. Under this assumption, what is the first letter of the capital of {e}? Answer with just the letter."
ALL = sorted(CAPITALS)
def cf_partner(e):  # a capital (of another country) whose first letter differs from the true one
    i = ALL.index(e)
    for k in range(1, len(ALL)):
        c = CAPITALS[ALL[(i + 7 * k) % len(ALL)]]
        if c[0].upper() != CAPITALS[e][0].upper():
            return c
def item(e, rule):
    if rule in ("cf_premise", "cf_memorised"):  # counterfactual premise: P(premise's letter) vs P(memorised true letter)
        c = cf_partner(e); it = fam.make("transform", e, "first_letter", 0)
        a = c[0] if rule == "cf_premise" else CAPITALS[e][0]
        return dataclasses.replace(it, user=CF.format(e=e, c=c), answer=a.upper(), rule=rule)
    c = CAPITALS[e].replace(" ", "")
    it = fam.make("transform", e, "first_letter", 0)
    r, a = {"first_letter": ("first letter", c[0]), "last_letter": ("last letter", c[-1]),
            "second_letter": ("second letter", c[1]), "second_last": ("second-to-last letter", c[-2])}[rule]
    return dataclasses.replace(it, user=TPL.format(r=r, e=e), answer=a.upper(), rule=rule)
RULES = sys.argv[sys.argv.index("--rules") + 1].split(",") if "--rules" in sys.argv else ["first_letter", "last_letter", "second_letter", "second_last", "cf_premise", "cf_memorised"]
if "--rules" in sys.argv: del sys.argv[sys.argv.index("--rules"):sys.argv.index("--rules") + 2]
groups = {"trained": sorted(sp.train_entities), "novel": sorted(set(CAPITALS) - set(sp.train_entities))}
out = {}
for name, path in [("base", None)] + [(p.split("/")[-3] + "/" + p.split("/")[-2], p) for p in sys.argv[2:]]:
    m = base if path is None else PeftModel.from_pretrained(base, path); m.eval(); res = {}
    for g, ents in groups.items():
        for rule in RULES:
            its = [item(e, rule) for e in ents]; ex = []
            for i in range(0, len(its), 16):
                b = encode_items(tok, spec, its[i:i+16]).to("cuda")
                with torch.no_grad():
                    lg = m(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False).logits
                ex.append(answer_logprobs(lg, b)[1].float().cpu())
            res[f"{g}/{rule}"] = round(torch.cat(ex).mean().item(), 3)
    # greedy answers, novel first_letter: capital's letter / country's own first letter / other
    kinds = Counter(); ex = []
    for e in groups["novel"]:
        it = item(e, "first_letter")
        ids = tok(render_prompt(tok, spec, it), return_tensors="pt", add_special_tokens=not spec.chat).input_ids.cuda()
        o = tok.decode(m.generate(ids, max_new_tokens=3, do_sample=False)[0, ids.shape[1]:], skip_special_tokens=True).strip()[:1].upper()
        k = "capital" if o == it.answer else "country_initial" if o == e[0].upper() else "other"
        kinds[k] += 1; ex.append((e, it.answer, o))
    res["novel_first_letter_greedy"] = dict(kinds); res["examples"] = ex[:10]
    print(name, res, flush=True); out[name] = res
    if path is not None: base = m.unload()
json.dump(out, open(sys.argv[1].rstrip("/") + "/../rule_probe" + ("_routeON" if __import__("os").environ.get("JSR_ROUTE") == "1" else "") + ("_" + "_".join(RULES) if len(RULES) < 6 else "") + ".json", "w"), indent=1)
