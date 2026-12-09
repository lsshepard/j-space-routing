"""Do bound J-span edits act as consistent world-model edits? (evaluation only, chain adapters)

Swap the country span (v1 band) or the capital span (v2 band) from a donor city's run and ask questions no
model was trained on: the country's name, its continent, its capital's name. Follows = the answer becomes the
donor's. Controls: a random subspace of the same shape. Run for the base model and every adapter under OUT.

    python -m jsr.chain_edits --out runs/chain
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random

import torch

from jsr.chain_bind import CAPITAL, LAYERS_ALL, MODEL, SHOTS, SMOKE, Design, RandSpan
from jsr.country_bind import Enc, Span, aligned, capture_donor, frac, hooks, interchange_fns, last_logits

CONTINENT = {"Peru": "South", "Chile": "South", "Cuba": "North", "Jamaica": "North", "Canada": "North",
             "Germany": "Europe", "Italy": "Europe", "Greece": "Europe", "Poland": "Europe", "Netherlands": "Europe",
             "Sweden": "Europe", "Norway": "Europe", "Finland": "Europe", "Hungary": "Europe", "Spain": "Europe",
             "Portugal": "Europe", "Denmark": "Europe", "Austria": "Europe", "Bulgaria": "Europe",
             "Ireland": "Europe", "Belgium": "Europe", "Switzerland": "Europe", "China": "Asia", "Iran": "Asia",
             "Thailand": "Asia", "Pakistan": "Asia", "Philippines": "Asia", "Iraq": "Asia", "Lebanon": "Asia",
             "Indonesia": "Asia", "Egypt": "Africa", "Tunisia": "Africa", "Kenya": "Africa"}
SHOT_CONT = {"France": "Europe", "Japan": "Asia", "Nepal": "Asia", "Oman": "Asia", "Uganda": "Africa",
             "Estonia": "Europe"}
READOUTS = {
    "country": ("The city of {c} is located in the country of", lambda k: k),
    "continent": ("The city of {c} is located on the continent of", lambda k: CONTINENT[k]),
    "capital": ("The capital of the country where the city of {c} is located is", lambda k: CAPITAL[k]),
}
SHOT_ANS = {"country": lambda k, cap: k, "continent": lambda k, cap: SHOT_CONT[k], "capital": lambda k, cap: cap}


def prompt(readout, country, city):
    q, f = READOUTS[readout]
    left, right = q.split("{c}")
    shots = "".join(f"{left}{c}{right} {SHOT_ANS[readout](k, cap)}.\n" for k, c, cap in SHOTS)
    pre = shots + left
    return {"text": pre + city + right, "cue": (len(pre) - 1, len(pre) + len(city)), "country": country,
            "ans": f(country), "readout": readout}


def evaluate(model, tok, design, spans, bands, log):
    from jsr.models import Handles
    from jsr.p3 import _token

    h = Handles(model)
    dev = next(model.parameters()).device
    model.eval()
    countries = [c for c in design.countries if c in CONTINENT]
    rng = Random(3)
    res = {}
    for readout in READOUTS:
        opts = sorted({READOUTS[readout][1](c) for c in countries})
        ids = torch.tensor([_token(tok, " " + o) for o in opts], device=dev)
        I, D = [], []
        for c in countries:
            for city in design.trained[c][: (1 if SMOKE else 4)]:
                dc = rng.choice([x for x in countries if READOUTS[readout][1](x) != READOUTS[readout][1](c)])
                I.append(prompt(readout, c, city))
                D.append(prompt(readout, dc, rng.choice(design.trained[dc])))

        def answers(spec=None):
            out = []
            with torch.no_grad():
                for s in range(0, len(I), 16):
                    R = Enc(tok, I[s:s + 16], dev)
                    fns = {}
                    if spec:
                        sp, ls = spec
                        Dn = Enc(tok, D[s:s + 16], dev)
                        fns = interchange_fns(sp, ls, aligned(R, Dn), capture_donor(model, h, Dn, ls), "span")
                    with hooks(h, fns):
                        out += [opts[int(j)] for j in last_logits(model, R)[:, ids].argmax(-1)]
            return out

        clean = answers()
        ok = [a == it["ans"] for a, it in zip(clean, I)]
        r = {"n": len(I), "acc": frac(ok), "chance": 1 / len(opts)}
        for name, sp, var in (("v1", spans["v1"], "v1"), ("v2", spans["v2"], "v2"),
                              ("v1_rand", spans["v1_rand"], "v1"), ("v2_rand", spans["v2_rand"], "v2")):
            got = answers((sp, list(bands[var])))
            r[f"{name}_follows"] = frac(g == d["ans"] for g, d, o in zip(got, D, ok) if o)
        res[readout] = r
        log({readout: r})
    return res


def main():
    from peft import PeftModel

    from jsr.models import load_lens, load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/chain")
    a = ap.parse_args()
    root = Path(a.out)
    base, tok, _ = load_model(MODEL, device="cuda")
    jl = load_lens(MODEL, "jlens")
    for l in list(jl.jacobians):
        jl.jacobians[l] = jl.jacobians[l].to("cuda")
    design = Design(tok)
    bands = json.loads((root / "bands.json").read_text())
    V1 = Span(base, tok, jl, design.all_countries, LAYERS_ALL)
    V2 = Span(base, tok, jl, design.capitals, LAYERS_ALL)
    spans = {"v1": V1, "v2": V2, "v1_rand": RandSpan(V1, 777), "v2_rand": RandSpan(V2, 778)}
    log = lambda r: print(json.dumps(r), flush=True)
    outp = root / "edits.json"
    res = json.loads(outp.read_text()) if outp.exists() else {}
    if "base" not in res:
        res["base"] = evaluate(base, tok, design, spans, bands, log)
        outp.write_text(json.dumps(res))
    for ad in sorted(root.glob("*_s*/adapter")):
        name = ad.parent.name
        if name in res:
            continue
        m = PeftModel.from_pretrained(base, str(ad))
        log({"adapter": name})
        res[name] = evaluate(m, tok, design, spans, bands, log)
        outp.write_text(json.dumps(res))
        base = m.unload()
    print("EDITS-DONE", flush=True)


if __name__ == "__main__":
    main()
