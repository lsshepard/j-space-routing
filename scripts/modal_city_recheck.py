"""City dose re-check on Modal: trained-country swap partners and task-irrelevant readout (post hoc).

    modal run --detach scripts/modal_city_recheck.py::launch
    modal run scripts/modal_city_recheck.py::analysis
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_p3 import cache, image as base_image

APP = "jspace-city-recheck"
root = Path("/dose") / "city-recheck-llama31-v1"
SEEDS = tuple(range(8))

app = modal.App(APP)
image = base_image.add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py")
results = modal.Volume.from_name("jspace-p3-dose-results", create_if_missing=True)
analysis_image = (modal.Image.debian_slim(python_version="3.12")
                  .add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py")
                  .add_local_file(Path(__file__).with_name("city_dose_analysis.py"), "/root/city_dose_analysis.py")
                  .add_local_file(Path(__file__).with_name("city_recheck_analysis.py"),
                                  "/root/city_recheck_analysis.py"))


@app.function(image=image, volumes={"/cache": cache, "/dose": results}, gpu=["A100-80GB", "H100"], cpu=8,
              memory=65536, timeout=3 * 3600, max_containers=8, retries=modal.Retries(max_retries=1, initial_delay=10.0))
def run_adapter(seed: int):
    import torch

    from jsr.city_dose import CityDesign
    from jsr.city_recheck import train_and_recheck
    from jsr.models import load_lens, load_model

    results.reload()
    model, tok, spec = load_model("llama3.1-8b-it", device="cuda")
    lens = load_lens("llama3.1-8b-it", "jlens")
    out = root / f"seed-{seed:02d}"

    def log(message):
        print(message, flush=True)
        results.commit()

    info = train_and_recheck(model, tok, spec, lens, CityDesign(tok, seed), out, log=log)
    info["gpu"] = torch.cuda.get_device_name(0)
    (out / "done.json").write_text(json.dumps(info))
    results.commit()
    return info


@app.function(image=analysis_image, volumes={"/dose": results}, cpu=8, memory=65536, timeout=3600)
def run_analysis():
    import sys
    import traceback

    sys.path.insert(0, "/root")
    from city_recheck_analysis import analyze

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
    for seed, outcome in zip(SEEDS, run_adapter.map(SEEDS, return_exceptions=True)):
        print(seed, outcome, flush=True)
    print(json.dumps(run_analysis.remote(), indent=1)[:6000], flush=True)


@app.local_entrypoint()
def analysis():
    print(json.dumps(run_analysis.remote(), indent=1)[:6000])
