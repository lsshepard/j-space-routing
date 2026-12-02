"""RL arm of the city study on Modal (8 seeds, same design and measures as the supervised core jobs).

    modal run --detach scripts/modal_rl.py::launch
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_p3 import cache, image as base_image

APP = "jspace-rl"
MODEL = "llama3.1-8b-it"
SEEDS = tuple(range(8))

app = modal.App(APP)
image = base_image.add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py")
results = modal.Volume.from_name("jspace-p3-dose-results", create_if_missing=True)
p3 = modal.Volume.from_name("jspace-p3-study-results")
root = Path("/dose/core-v1")


@app.function(image=image, volumes={"/cache": cache, "/dose": results, "/p3study": p3}, gpu=["H100", "A100-80GB"],
              cpu=8, memory=65536, timeout=4 * 3600, max_containers=8,
              retries=modal.Retries(max_retries=1, initial_delay=10.0))
def rl_job(seed: int):
    from jsr.city_core import LAYERS, detection, mediation, probe, train_rl, transplant, transplant_items
    from jsr.city_dose import CityDesign, behaviour
    from jsr.models import load_lens, load_model
    from jsr.p3 import _token
    from jsr.projected_refit import fit_projected

    name = f"city-rl-{seed:02d}"
    results.reload()
    if (root / f"{name}.json").exists():
        return "cached"
    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL, "jlens")
    design = CityDesign(tok, seed)
    items, _, _, _ = transplant_items(design)
    cities = {c: design.trained[c] + design.siblings[c] for c in design.countries}
    sft = json.loads((root / f"city-main-{seed:02d}.json").read_text())
    out = {"seed": seed, "method": "rl", "design": design.manifest(), "step0": sft["step0"]}
    model = train_rl(model, tok, spec, design, f"/dose/rl-v1/adapters/seed-{seed:02d}", log=print)
    results.commit()
    model.eval()
    eval_items = [it for _, it in design.eval_items()]
    beh = behaviour(model, tok, eval_items, next(model.parameters()).device)
    out["end"] = {"behaviour": [{"country": it.entity, "city": it.meta["city"], "gold": it.answer.strip(),
                                 "prediction": b["prediction"]} for it, b in zip(eval_items, beh)],
                  "transplant": transplant(model, tok, spec, lens, design),
                  "detect_original": detection(model, tok, spec, lens, items, design.countries),
                  "probe": probe(model, tok, spec, lens, design.countries, cities),
                  "mediation": mediation(model, tok, spec, lens, items, design.countries, seed=seed)}
    merged = model.merge_and_unload()
    bank = tuple(sorted(_token(tok, " " + c) for c in design.countries))
    corpus = json.loads(Path("/p3study/geography-llama31-v1/refit_corpus.json").read_text())["fit"]
    refit = fit_projected(merged, tok, corpus, bank, source_layers=LAYERS)
    out["end"]["detect_refit"] = detection(merged, tok, spec, refit, items, design.countries)
    (root / f"{name}.json").write_text(json.dumps(out))
    results.commit()
    return name


@app.local_entrypoint()
def launch():
    for seed, outcome in zip(SEEDS, rl_job.map(SEEDS, return_exceptions=True)):
        print(seed, outcome, flush=True)
