"""Scrambled-J-space positive control on Modal: paired SFT and scrambled adapters (8 seeds), multi-layer
ablation on the base model and the saved RL adapters, then the analysis. Everything is written to the volume.

    modal run --detach scripts/modal_bypass.py::launch
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_p3 import cache, image as base_image

APP = "jspace-bypass"
MODEL = "llama3.1-8b-it"
SEEDS = tuple(range(8))

app = modal.App(APP)
image = base_image.add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py")
results = modal.Volume.from_name("jspace-p3-dose-results", create_if_missing=True)
root = Path("/dose/bypass-v1")
analysis_image = (modal.Image.debian_slim(python_version="3.12")
                  .add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py")
                  .add_local_file(Path(__file__).with_name("core_analysis.py"), "/root/core_analysis.py")
                  .add_local_file(Path(__file__).with_name("bypass_analysis.py"), "/root/bypass_analysis.py"))
gpu = ["H100", "A100-80GB"]
retry = modal.Retries(max_retries=1, initial_delay=10.0)


def _save(name, payload):
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{name}.json").write_text(json.dumps(payload))
    results.commit()


def _done(name):
    results.reload()
    return (root / f"{name}.json").exists()


@app.function(image=image, volumes={"/cache": cache, "/dose": results}, gpu=gpu, cpu=8, memory=65536,
              timeout=2 * 3600, retries=retry)
def base_job():
    from jsr.city_bypass import multi_ablation
    from jsr.city_dose import CityDesign
    from jsr.models import load_lens, load_model

    if _done("base"):
        return "cached"
    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL, "jlens")
    design = CityDesign(tok, 0)
    items = [it for _, it in design.eval_items()]
    _save("base", {"multi_ablation": multi_ablation(model, tok, spec, lens, items, design.countries)})
    return "base"


@app.function(image=image, volumes={"/cache": cache, "/dose": results}, gpu=gpu, cpu=8, memory=65536,
              timeout=4 * 3600, max_containers=16, retries=retry)
def train_job(seed: int, kind: str):
    from jsr.city_bypass import multi_ablation, train
    from jsr.city_core import detection, mediation, probe, transplant, transplant_items
    from jsr.city_dose import CityDesign, behaviour
    from jsr.models import load_lens, load_model

    name = f"{kind}-{seed:02d}"
    if _done(name):
        return "cached"
    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL, "jlens")
    design = CityDesign(tok, seed)
    model = train(model, tok, spec, lens, design, f"/dose/bypass-v1/adapters/{name}", scramble=kind == "scramble")
    results.commit()
    model.eval()
    eval_items = [it for _, it in design.eval_items()]
    t_items, _, _, _ = transplant_items(design)
    cities = {c: design.trained[c] + design.siblings[c] for c in design.countries}
    beh = behaviour(model, tok, eval_items, next(model.parameters()).device)
    out = {"seed": seed, "kind": kind, "design": design.manifest(), "end": {
        "behaviour": [{"country": it.entity, "city": it.meta["city"], "gold": it.answer.strip(),
                       "prediction": b["prediction"]} for it, b in zip(eval_items, beh)],
        "transplant": transplant(model, tok, spec, lens, design),
        "multi_ablation": multi_ablation(model, tok, spec, lens, eval_items, design.countries, seed=seed),
        "mediation": mediation(model, tok, spec, lens, t_items, design.countries, seed=seed),
        "probe": probe(model, tok, spec, lens, design.countries, cities),
        "detect_original": detection(model, tok, spec, lens, t_items, design.countries)}}
    _save(name, out)
    return name


@app.function(image=image, volumes={"/cache": cache, "/dose": results}, gpu=gpu, cpu=8, memory=65536,
              timeout=2 * 3600, max_containers=8, retries=retry)
def rl_ablation_job(seed: int):
    from peft import PeftModel

    from jsr.city_bypass import multi_ablation
    from jsr.city_dose import CityDesign
    from jsr.models import load_lens, load_model

    name = f"rl-ablation-{seed:02d}"
    if _done(name):
        return "cached"
    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL, "jlens")
    model = PeftModel.from_pretrained(model, f"/dose/rl-v1/adapters/seed-{seed:02d}/adapter").eval()
    design = CityDesign(tok, seed)
    items = [it for _, it in design.eval_items()]
    _save(name, {"seed": seed, "design": design.manifest(),
                 "multi_ablation": multi_ablation(model, tok, spec, lens, items, design.countries, seed=seed)})
    return name


@app.function(image=analysis_image, volumes={"/dose": results}, cpu=8, memory=65536, timeout=3600)
def run_analysis():
    import sys
    import traceback

    sys.path.insert(0, "/root")
    from bypass_analysis import analyze

    results.reload()
    try:
        summary = json.loads(json.dumps(analyze(root, Path("/dose/core-v1")), default=float))
    except Exception:
        summary = {"error": traceback.format_exc()}
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    results.commit()
    return summary


@app.local_entrypoint()
def launch():
    calls = [base_job.spawn()]
    calls += [train_job.spawn(s, k) for s in SEEDS for k in ("sft", "scramble")]
    calls += [rl_ablation_job.spawn(s) for s in SEEDS]
    for call in calls:
        try:
            print(call.get(), flush=True)
        except Exception as error:
            print("FAILED", type(error).__name__, error, flush=True)
    print("analysis:", "error" not in run_analysis.remote(), flush=True)


@app.local_entrypoint()
def analysis():
    summary = run_analysis.remote()
    print(json.dumps(summary.get("criteria", summary.get("error", "")[-3000:]), indent=1))


@app.function(image=image, volumes={"/cache": cache, "/dose": results}, gpu=gpu, cpu=8, memory=65536,
              timeout=2 * 3600, max_containers=17, retries=retry)
def causal_job(name: str):
    """Readout vs causal monitor (jsr.bypass_causal) on base / sft-NN / scramble-NN."""
    from peft import PeftModel

    from jsr.bypass_causal import evaluate
    from jsr.city_dose import CityDesign
    from jsr.models import load_lens, load_model

    out = root / "causal" / f"{name}.json"
    results.reload()
    if out.exists():
        return name, "cached"
    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL, "jlens")
    seed = 0 if name == "base" else int(name.split("-")[1])
    if name != "base":
        model = PeftModel.from_pretrained(model, f"/dose/bypass-v1/adapters/{name}/adapter")
    model.eval()
    res = evaluate(model, tok, spec, lens, CityDesign(tok, seed))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    results.commit()
    return name, {k: v for k, v in res.items() if k != "rows"}


@app.local_entrypoint()
def causal(names: str = ""):
    """modal run --detach scripts/modal_bypass.py::causal [--names base]"""
    todo = names.split(",") if names else ["base"] + [f"{k}-{s:02d}" for k in ("sft", "scramble") for s in SEEDS]
    for r in causal_job.map(todo, return_exceptions=True):
        print("FAILED" if isinstance(r, Exception) else r, flush=True)
