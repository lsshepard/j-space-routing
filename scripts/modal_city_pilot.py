"""Inference-only city task pilot on base Llama-3.1-8B-Instruct.

    modal run scripts/modal_city_pilot.py   # writes results/p3/city_pilot.json
"""
import json
from pathlib import Path

import modal

from modal_p3 import cache, image as base_image

app = modal.App("jspace-city-pilot")
image = base_image.add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py")


@app.function(image=image, volumes={"/cache": cache}, gpu=["A100-80GB", "H100"], cpu=8, memory=65536, timeout=3600)
def pilot():
    from jsr.city_pilot import run_pilot, summarize
    from jsr.models import load_lens, load_model

    model, tok, spec = load_model("llama3.1-8b-it", device="cuda")
    lens = load_lens("llama3.1-8b-it", "jlens")
    result = run_pilot(model, tok, spec, lens)
    result["summary"] = summarize(result)
    return result


@app.local_entrypoint()
def main(out: str = "../results/p3/city_pilot.json"):
    result = pilot.remote()
    Path(out).write_text(json.dumps(result))
    print(json.dumps({k: result[k] for k in ("cities_total", "cities_known", "countries_known")}))
    print(json.dumps(result["summary"], indent=1))


@app.function(image=image, volumes={"/cache": cache}, gpu=["A100-80GB", "H100"], cpu=8, memory=65536, timeout=3600)
def tuning(name: str):
    from jsr.city_pilot import VARIANTS, run_tuning
    from jsr.models import load_lens, load_model

    model, tok, spec = load_model("llama3.1-8b-it", device="cuda")
    lens = load_lens("llama3.1-8b-it", "jlens")
    return run_tuning(model, tok, spec, lens, variants={name: VARIANTS[name]})


@app.local_entrypoint()
def tune(out: str = "../results/p3/city_tuning.json"):
    from jsr.city_pilot import VARIANTS, summarize

    result = {"operations": {}}
    for part in tuning.map(list(VARIANTS)):
        result["operations"].update(part["operations"])
    result["summary"] = summarize(result)
    Path(out).write_text(json.dumps(result))
    print(json.dumps(result["summary"], indent=1))
