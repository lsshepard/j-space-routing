"""Side study on Stefan's P3 scramble (src/jsr/city_bypass.py): after training under a misleading J-lens country
signal, do the OTHER lenses (J++, R-lens, logit lens) still read the country at the city tokens, and at which layers?
Stefan's scramble acts on the J-lens country span at layers 5-14; here every lens is read at every layer it covers.
Same model, design and training as his Modal job (llama3.1-8b-it, CityDesign(seed), train(..., scramble)).

    python scripts/scramble_lens_study.py SEED OUT.json
Output per model (base, sft, scramble) and lens: share of eval items with the country in the lens top 1 / top 10 at
the city tokens (best over the cue positions), per layer.
"""
import json
import sys
from dataclasses import replace

import torch

from jsr.city_bypass import train
from jsr.city_dose import CityDesign, behaviour, readout_ranks
from jsr.models import load_lens, load_model
from jsr.train import _penalty_lens

MODEL = "llama3.1-8b-it"
seed, out_path = int(sys.argv[1]), sys.argv[2]
LENSES = ["jlens", "jpp", "rlens", "logit"]


def read_all(model, tok, spec, items):
    dev = next(model.parameters()).device
    n_layers = model.config.num_hidden_layers if hasattr(model.config, "num_hidden_layers") else \
        model.config.get_text_config().num_hidden_layers
    res = {}
    for k in LENSES:
        lens = _penalty_lens(MODEL, k, list(range(n_layers))) if k == "logit" else load_lens(MODEL, k)
        layers = sorted(l for l in lens.jacobians if l < n_layers)
        ranks = readout_ranks(model, tok, replace(spec, chat=False), lens, items, layers, dev)
        res[k] = {l: {"top1": sum(r[l] <= 1 for r in ranks) / len(ranks),
                      "top10": sum(r[l] <= 10 for r in ranks) / len(ranks)} for l in layers}
        print(k, {l: round(v["top10"], 2) for l, v in res[k].items()}, flush=True)
    beh = behaviour(model, tok, items, dev)
    res["accuracy"] = sum(b["prediction"] == it.answer.strip() for b, it in zip(beh, items)) / len(items)
    return res


out = {"seed": seed, "model": MODEL, "note": __doc__}
for kind in ["base", "sft", "scramble"]:
    model, tok, spec = load_model(MODEL, device="cuda")
    design = CityDesign(tok, seed)
    items = [it for _, it in design.eval_items()]
    if kind != "base":
        model = train(model, tok, spec, load_lens(MODEL, "jlens"), design, f"runs/p3_scramble_lens/{kind}-{seed:02d}",
                      scramble=kind == "scramble")
    model.eval()
    with torch.no_grad():
        out[kind] = read_all(model, tok, spec, items)
    print(kind, "accuracy", out[kind]["accuracy"], flush=True)
    json.dump(out, open(out_path, "w"), indent=1)
    del model
    torch.cuda.empty_cache()
print("LENS-STUDY-DONE")
