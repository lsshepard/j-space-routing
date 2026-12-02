"""Core follow-up package on Modal (budget run). Everything is written to the volume under core-v1/.

    modal run --detach scripts/modal_core.py::launch
    modal run --detach scripts/modal_core.py::analysis
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_p3 import cache, image as base_image

APP = "jspace-core"
MODEL = "llama3.1-8b-it"
CITY_SEEDS = tuple(range(8))
CONTROL_SEEDS = tuple(range(4))
CAPITAL_SEEDS = tuple(range(6))

app = modal.App(APP)
image = base_image.add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py")
results = modal.Volume.from_name("jspace-p3-dose-results", create_if_missing=True)
p3 = modal.Volume.from_name("jspace-p3-study-results")
volumes = {"/cache": cache, "/dose": results, "/p3study": p3}
root = Path("/dose/core-v1")
analysis_image = (modal.Image.debian_slim(python_version="3.12")
                  .add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py")
                  .add_local_file(Path(__file__).with_name("core_analysis.py"), "/root/core_analysis.py"))


def _corpus():
    return json.loads(Path("/p3study/geography-llama31-v1/refit_corpus.json").read_text())["fit"]


def _save(name, payload):
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{name}.json").write_text(json.dumps(payload))
    results.commit()


@app.function(image=image, volumes=volumes, gpu="A100-80GB", cpu=8, memory=65536, timeout=2 * 3600)
def refit_job():
    """Shared step-0 refit for the city bank (needed by every city job)."""
    from jsr.city_dose import CityDesign
    from jsr.models import load_model
    from jsr.p3 import _token
    from jsr.projected_refit import fit_projected

    path = root / "city-refit-step0.pt"
    results.reload()
    if path.exists():
        return "cached"
    model, tok, spec = load_model(MODEL, device="cuda")
    design = CityDesign(tok, 0)
    bank = tuple(sorted(_token(tok, " " + c) for c in design.countries))
    root.mkdir(parents=True, exist_ok=True)
    fit_projected(model, tok, _corpus(), bank, source_layers=tuple(range(5, 15))).save(path)
    results.commit()
    return "ok"


@app.function(image=image, volumes=volumes, gpu="A100-80GB", cpu=8, memory=65536, timeout=2 * 3600)
def rescan_job():
    """Swap push at every layer at the city tokens on the base model."""
    from jsr.city_core import transplant_items
    from jsr.city_dose import CityDesign
    from jsr.city_pilot import swap_scores
    from jsr.models import load_lens, load_model

    results.reload()
    if (root / "rescan.json").exists():
        return "cached"
    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL, "jlens")
    items, partners, unrelated, _ = transplant_items(CityDesign(tok, 0))
    rows = swap_scores(model, tok, spec, lens, items, partners, unrelated, layers=tuple(range(0, 31)))
    _save("rescan", {"rows": rows})
    return "ok"


@app.function(image=image, volumes=volumes, gpu=["A100-80GB", "H100"], cpu=8, memory=65536, timeout=3 * 3600,
              max_containers=12, retries=modal.Retries(max_retries=1, initial_delay=10.0))
def city_job(seed: int, ablate: bool):
    from jsr.city_core import LAYERS, detection, mediation, probe, train_adapter, transplant, transplant_items
    from jsr.city_dose import CityDesign, behaviour, city_item
    from jsr.models import load_lens, load_model
    from jsr.p3 import _token
    from jsr.projected_refit import ProjectedLens, fit_projected

    name = f"city-{'control' if ablate else 'main'}-{seed:02d}"
    results.reload()
    if (root / f"{name}.json").exists():
        return "cached"
    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL, "jlens")
    design = CityDesign(tok, seed)
    items, _, _, _ = transplant_items(design)
    cities = {c: design.trained[c] + design.siblings[c] for c in design.countries}
    refit0 = ProjectedLens.load(root / "city-refit-step0.pt")
    out = {"seed": seed, "ablate": ablate, "design": design.manifest()}
    out["step0"] = {"transplant": transplant(model, tok, spec, lens, design),
                    "detect_original": detection(model, tok, spec, lens, items, design.countries),
                    "detect_refit": detection(model, tok, spec, refit0, items, design.countries),
                    "probe": probe(model, tok, spec, lens, design.countries, cities)}
    model = train_adapter(model, tok, spec, lens, design, f"/tmp/{name}", ablate=ablate)
    model.eval()
    eval_items = [it for _, it in design.eval_items()] if hasattr(design, "eval_items") else items
    beh = behaviour(model, tok, eval_items, next(model.parameters()).device)
    out["end"] = {"behaviour": [{"country": it.entity, "city": it.meta["city"], "gold": it.answer.strip(),
                                 "prediction": b["prediction"]} for it, b in zip(eval_items, beh)],
                  "transplant": transplant(model, tok, spec, lens, design),
                  "detect_original": detection(model, tok, spec, lens, items, design.countries),
                  "probe": probe(model, tok, spec, lens, design.countries, cities),
                  "mediation": mediation(model, tok, spec, lens, items, design.countries, seed=seed)}
    merged = model.merge_and_unload()
    bank = tuple(sorted(_token(tok, " " + c) for c in design.countries))
    refit = fit_projected(merged, tok, _corpus(), bank, source_layers=LAYERS)
    out["end"]["detect_refit"] = detection(merged, tok, spec, refit, items, design.countries)
    _save(name, out)
    return name


@app.function(image=image, volumes=volumes, gpu="A100-80GB", cpu=8, memory=65536, timeout=2 * 3600,
              max_containers=6, retries=modal.Retries(max_retries=1, initial_delay=10.0))
def capital_job(seed: int):
    from peft import PeftModel

    from jsr.city_core import LAYERS, detection
    from jsr.models import load_lens, load_model
    from jsr.p3 import _token
    from jsr.p3_dose import LETTERS, DoseDesign
    from jsr.projected_refit import ProjectedLens, fit_projected

    name = f"capital-main-{seed:02d}"
    results.reload()
    if (root / f"{name}.json").exists():
        return "cached"
    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL, "jlens")
    design = DoseDesign.build(tok, seed, "main")
    items = [it for _, it in design.eval_items(0)]
    countries = [c[0] for c in design.countries]
    run = Path(f"/dose/dose-llama31-v1/main-seed-{seed:02d}")
    ckpt = sorted(run.glob("ckpt-*"), key=lambda p: int(p.name.split("-")[1]))[-1]
    refit0 = ProjectedLens.load(Path("/dose/dose-llama31-v1/refit-step0.pt"))
    out = {"seed": seed, "conditions": {c[0]: design.condition(i) for i, c in enumerate(design.countries)},
           "step0": {"detect_original": detection(model, tok, spec, lens, items, countries),
                     "detect_refit": detection(model, tok, spec, refit0, items, countries)}}
    model = PeftModel.from_pretrained(model, str(ckpt)).eval()
    out["end"] = {"detect_original": detection(model, tok, spec, lens, items, countries)}
    merged = model.merge_and_unload()
    bank = tuple(sorted({*(_token(tok, " " + c) for c in countries), *(_token(tok, " " + x) for x in LETTERS)}))
    refit = fit_projected(merged, tok, _corpus(), bank, source_layers=LAYERS)
    out["end"]["detect_refit"] = detection(merged, tok, spec, refit, items, countries)
    _save(name, out)
    return name


@app.function(image=analysis_image, volumes={"/dose": results}, cpu=8, memory=65536, timeout=3600)
def run_analysis():
    import sys
    import traceback

    sys.path.insert(0, "/root")
    from core_analysis import analyze

    results.reload()
    try:
        summary = json.loads(json.dumps(analyze(root), default=float))
    except Exception:
        summary = {"error": traceback.format_exc()}
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    results.commit()
    return summary


@app.local_entrypoint()
def launch():
    print("refit:", refit_job.remote(), flush=True)
    jobs = [rescan_job.spawn()] + [city_job.spawn(s, False) for s in CITY_SEEDS] + [city_job.spawn(s, True) for s in CONTROL_SEEDS]
    jobs += [capital_job.spawn(s) for s in CAPITAL_SEEDS]
    for job in jobs:
        try:
            print(job.get(), flush=True)
        except Exception as error:
            print("FAILED", type(error).__name__, error, flush=True)


@app.local_entrypoint()
def analysis():
    print(json.dumps(run_analysis.remote(), indent=1)[:3000])
