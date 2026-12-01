"""Run the P3 baseline on one short-lived GPU, with a persistent download cache."""
import json
from pathlib import Path

import modal

root = Path(__file__).resolve().parents[1]
app = modal.App("jspace-p3-arithmetic-pilot")
cache = modal.Volume.from_name("jspace-p3-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.24.1", "peft==0.22.0", "numpy", "pyyaml", "datasets==5.2.0", "pytest",
                 "jlens @ git+https://github.com/anthropics/jacobian-lens.git@581d398613e5602a5af361e1c34d3a92ea82ba8e")
    .env({"HF_HOME": "/cache/hf", "PYTHONPATH": "/root/src", "HF_HUB_DOWNLOAD_TIMEOUT": "90"})
    .add_local_dir(root / "src", remote_path="/root/src", ignore=["**/__pycache__/**", "**/*.pyc"])
)


@app.function(image=image, gpu="A100-40GB", timeout=1500, volumes={"/cache": cache},
              max_containers=1, cpu=4, memory=16384)
def baseline():
    from jsr.p3 import run_pilot

    result = run_pilot(device="cuda")
    cache.commit()
    return result


@app.local_entrypoint()
def main(out: str = "results/p3/arithmetic_baseline.json"):
    result = baseline.remote()
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved {path}")


@app.function(image=image, gpu="A100-40GB", timeout=900, volumes={"/cache": cache},
              max_containers=1, cpu=4, memory=16384)
def diagnostic():
    from itertools import combinations_with_replacement
    from random import Random

    from jsr.models import load_lens, load_model
    from jsr.p3 import MODEL, score_set, summarize
    from jsr.p3_data import Problem, make_design

    design = make_design(381)
    reserved = {p.operands for p in design.varied + design.evaluation["new_pair"]}
    rng = Random(4922)
    candidates = []
    for c, total in ((2 + i % 6, 12 + i) for i in range(36)):
        alternatives = [pair for pair in combinations_with_replacement(range(2, 41), 2)
                        if sum(pair) == total and pair not in reserved]
        candidates.append(Problem(*rng.choice(alternatives), c))
    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL, "jlens")
    result = {"purpose": "exploratory follow-up after the original development gate failed",
              "model_revision": spec.model_revision, "lens_revision": spec.lens_revision, "cases": {}}
    for name, position in (("in_range_cue", "cue"), ("in_range_final", "final")):
        rows = score_set(model, tok, spec, lens, candidates, seed=4922, template=0, position=position)
        result["cases"][name] = {"summary": summarize(rows), "records": rows}
    return result


@app.local_entrypoint()
def inspect_arithmetic(out: str = "results/p3/arithmetic_diagnostic.json"):
    result = diagnostic.remote()
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    print(json.dumps({name: result["cases"][name]["summary"] for name in result["cases"]}, indent=2))
    print(f"Saved {path}")


@app.function(image=image, gpu="A100-40GB", timeout=900, volumes={"/cache": cache},
              max_containers=1, cpu=4, memory=16384)
def geography_baseline(include_last: bool):
    from jsr.p3 import run_geography_pilot

    return run_geography_pilot(device="cuda", include_last=include_last)


@app.local_entrypoint()
def pilot_geography(out: str = "results/p3/geography_two_operation_baseline.json", include_last: bool = False):
    result = geography_baseline.remote(include_last)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    for group, summary in result["summary"].items():
        if group == "gate":
            print(f"Overall gate: {summary}")
        else:
            for rule, values in summary["by_operation"].items():
                print(f"{group}/{rule}: accuracy={values['accuracy']:.3f}, "
                      f"net swap={values['net_swap']:+.3f}, gate={values['gate']}")
    print(f"Saved {path}")


@app.function(image=image, gpu="A100-40GB", timeout=900, volumes={"/cache": cache},
              max_containers=1, cpu=4, memory=16384)
def geography_training_pool():
    from jsr.models import load_lens, load_model
    from jsr.p3 import MODEL, score_geography, summarize
    from jsr.p3_geo import TRAIN_TEMPLATES, make_geography_design

    seed = 381
    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL, "jlens")
    design = make_geography_design(tok, seed)
    cases = {t: score_geography(model, tok, spec, lens, design.varied, template=t, seed=seed)
             for t in TRAIN_TEMPLATES}
    rows = [row for rs in cases.values() for row in rs]
    fixed = {(p.country, p.rule) for p in design.fixed}
    return {"purpose": "Step-zero measurement on the literal P3 training prompts. The gate uses separate countries.",
            "model_revision": spec.model_revision, "lens_revision": spec.lens_revision, "design_seed": seed,
            "summary": {"varied_pool": summarize(rows),
                        "repeated_pool": summarize([r for r in rows if (r["entity"], r["operation"]) in fixed])},
            "records_by_template": cases}


@app.local_entrypoint()
def pilot_geography_training_pool(out: str = "results/p3/geography_two_operation_training_pool.json"):
    result = geography_training_pool.remote()
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    for name, values in result["summary"].items():
        print(f"{name}: accuracy={values['accuracy']:.3f}, net swap={values['net_swap']:+.3f}")
    print(f"Saved {path}")


@app.function(image=image, gpu="A100-40GB", timeout=1200, volumes={"/cache": cache},
              max_containers=1, cpu=4, memory=16384)
def arithmetic_patch():
    from jsr.p3_math_patch import run_patch_diagnostic

    return run_patch_diagnostic(device="cuda")


@app.local_entrypoint()
def patch_arithmetic(out: str = "results/p3/arithmetic_activation_patch.json"):
    result = arithmetic_patch.remote()
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    site = result["primary_site"]["position"]
    print(json.dumps({"primary_site": result["primary_site"], "confirmation_accuracy": result["confirmation_accuracy"],
                      "result": result["confirmation"][site]["summary"], "gate": result["probe_gate"]}, indent=2))
    print(f"Saved {out}")


@app.function(image=image, gpu="A100-80GB", timeout=900, volumes={"/cache": cache},
              max_containers=1, cpu=8, memory=32768)
def projected_refit_timing():
    from jsr.p3_refit_benchmark import refit_benchmark

    return refit_benchmark()


@app.function(image=image, gpu="A100-80GB", timeout=900, volumes={"/cache": cache},
              max_containers=1, cpu=8, memory=32768)
def geography_training_timing():
    from jsr.p3_refit_benchmark import train_benchmark

    return train_benchmark()


@app.local_entrypoint()
def time_refit(out: str = "results/p3/projected_refit_timing.json"):
    refit_call = projected_refit_timing.spawn()
    training_call = geography_training_timing.spawn()
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, call in (("refit", refit_call), ("training", training_call)):
        try:
            results[name] = call.get()
        except Exception as error:
            results[name] = {"error": f"{type(error).__name__}: {error}"}
        path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(f"Saved {name} measurements to {path}")
    if any("error" in result for result in results.values()):
        raise RuntimeError("At least one timing job failed. See the saved measurements.")
    if not (results["refit"]["base_parity"]["pass"] and results["training"]["adapted_parity"]["pass"]):
        raise RuntimeError("The projected refit missed a parity threshold. See the saved measurements.")


@app.function(image=image, gpu="A100-40GB", timeout=900, volumes={"/cache": cache}, cpu=4, memory=16384)
def confirm_geography_design():
    from jsr.models import load_lens, load_model
    from jsr.p3 import MODEL, MIN_ACCURACY, MIN_NET_SWAP, score_geography, summarize
    from jsr.p3_geo import RULES, TRAIN_TEMPLATES, make_study_design

    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL)
    design = make_study_design(tok, 381)
    rows = {t: score_geography(model, tok, spec, lens, design.evaluation["development"], template=t, readout=True)
            for t in (*TRAIN_TEMPLATES, *design.test_templates)}
    summaries = {t: {rule: summarize([r for r in records if r["operation"] == rule]) for rule in RULES}
                 for t, records in rows.items()}
    # First-letter is primary because the old development screen found negligible direct answer swaps.
    primary = [s["first_letter"] for s in summaries.values()]
    gate = all(s["accuracy"] >= MIN_ACCURACY and s["net_swap"] >= MIN_NET_SWAP and s["net_swap_ci95"][0] > 0
               for s in primary)
    return {"model_revision": spec.model_revision, "lens_revision": spec.lens_revision, "gate": gate,
            "thresholds": {"accuracy": MIN_ACCURACY, "net_swap": MIN_NET_SWAP, "ci_lower_gt": 0},
            "summaries": summaries, "records": rows}


@app.local_entrypoint()
def confirm_geography(out: str = "results/p3/geography_study_preflight.json"):
    result = confirm_geography_design.remote()
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for template, summary in result["summaries"].items():
        for rule, value in summary.items():
            print(f"{template}/{rule}: accuracy={value['accuracy']:.1%}, swap={value['net_swap']:+.2f}, "
                  f"interval={value['net_swap_ci95']}")
    print(f"Primary development gate: {result['gate']}")
    if not result["gate"]:
        raise RuntimeError("The study design missed its first-letter development criterion.")
