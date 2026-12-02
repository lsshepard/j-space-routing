"""Run the within-adapter dose study on Modal.

    modal run scripts/modal_dose.py::gate      # base-model gate and shared step-0 refit
    modal run scripts/modal_dose.py::launch    # all adapters in parallel
    modal volume get jspace-p3-dose-results / results/p3/dose
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_p3 import cache, image as base_image

APP = "jspace-p3-dose"
STUDY = "dose-llama31-v1"
MODEL = "llama3.1-8b-it"
MAIN_SEEDS = tuple(range(12))
CF_SEEDS = tuple(range(6))
MIN_ACCURACY = 0.85
MIN_FLIP_OVER_CONTROL = 0.10

app = modal.App(APP)
image = base_image.add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py")
results = modal.Volume.from_name("jspace-p3-dose-results", create_if_missing=True)
p3 = modal.Volume.from_name("jspace-p3-study-results")
root = Path("/dose") / STUDY
volumes = {"/cache": cache, "/dose": results, "/p3study": p3}
gpu = ["A100-80GB", "H100"]


def _corpus():
    return json.loads(Path("/p3study/geography-llama31-v1/refit_corpus.json").read_text())


def _bank(tok, design):
    from jsr.p3 import _token
    from jsr.p3_dose import LETTERS

    return tuple(sorted({*(_token(tok, " " + c[0]) for c in design.countries), *(_token(tok, " " + x) for x in LETTERS)}))


def _flip(rows, kind):
    values = [float(edited[1] > edited[0]) for row in rows for layer in row["layers"].values()
              for edited in layer[kind]]
    return sum(values) / len(values)


@app.function(image=image, volumes=volumes, gpu=gpu, cpu=8, memory=65536, timeout=3600)
def run_gate():
    import torch

    from jsr.models import load_lens, load_model
    from jsr.p3_dose import LAYERS, DoseDesign, score_battery
    from jsr.projected_refit import fit_projected

    root.mkdir(parents=True, exist_ok=True)
    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL, "jlens")
    design = DoseDesign.build(tok, 0, "main")
    rows, extra = score_battery(model, tok, spec, lens, design, 0, readout=True)
    accuracy = sum(r["correct"] for r in rows) / len(rows)
    flips = {k: _flip(rows, k) for k in ("concept", "random", "unrelated", "answer")}
    onehop = sum(r["prediction"] == r["country"][0].upper() for r in extra["onehop"]) / len(extra["onehop"])
    sibling = sum(r["prediction"] == r["country"][0].upper() for r in extra["sibling"]) / len(extra["sibling"])
    summary = {"accuracy": accuracy, "flip": flips, "onehop_accuracy": onehop, "sibling_accuracy": sibling,
               "gpu": torch.cuda.get_device_name(0),
               "gate": accuracy >= MIN_ACCURACY and flips["concept"] - flips["unrelated"] >= MIN_FLIP_OVER_CONTROL}
    (root / "gate.json").write_text(json.dumps({"summary": summary, "rows": rows, **extra}))
    corpus = _corpus()
    fitted = fit_projected(model, tok, corpus["fit"], _bank(tok, design), source_layers=LAYERS)
    fitted.save(root / "refit-step0.pt")
    results.commit()
    return summary


@app.function(image=image, volumes=volumes, gpu=gpu, cpu=8, memory=65536, timeout=3 * 3600,
              max_containers=18, retries=modal.Retries(max_retries=1, initial_delay=10.0))
def run_adapter(kind: str, seed: int):
    import torch

    from jsr.models import load_lens, load_model
    from jsr.p3_dose import LAYERS, DoseDesign, train_and_evaluate
    from jsr.projected_refit import ProjectedLens, fit_projected

    results.reload()
    model, tok, spec = load_model(MODEL, device="cuda")
    lens = load_lens(MODEL, "jlens")
    design = DoseDesign.build(tok, seed, kind)
    out = root / f"{kind}-seed-{seed:02d}"
    corpus = _corpus()
    bank = _bank(tok, design)

    def log(message):
        print(message, flush=True)
        results.commit()

    def refit(merged):
        return fit_projected(merged, tok, corpus["fit"], bank, source_layers=LAYERS)

    info = train_and_evaluate(model, tok, spec, lens, design, out, refit=refit,
                              refit_step0=ProjectedLens.load(root / "refit-step0.pt"), log=log)
    info["gpu"] = torch.cuda.get_device_name(0)
    (out / "done.json").write_text(json.dumps(info))
    results.commit()
    return info


@app.local_entrypoint()
def gate():
    summary = run_gate.remote()
    print(json.dumps(summary, indent=2))
    if not summary["gate"]:
        raise SystemExit("Gate failed: do not launch.")


@app.local_entrypoint()
def launch():
    jobs = [("main", s) for s in MAIN_SEEDS] + [("cf", s) for s in CF_SEEDS]
    for (kind, seed), outcome in zip(jobs, run_adapter.starmap(jobs, return_exceptions=True)):
        print(kind, seed, outcome, flush=True)


analysis_image = (modal.Image.debian_slim(python_version="3.12")
                  .add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py")
                  .add_local_file(Path(__file__).with_name("p3_dose_analysis.py"), "/root/p3_dose_analysis.py"))


@app.function(image=analysis_image, volumes={"/dose": results}, cpu=8, memory=98304, timeout=3600)
def run_analysis():  # noqa: D103
    import sys

    sys.path.insert(0, "/root")
    from p3_dose_analysis import analyze

    import traceback

    results.reload()
    try:
        summary = json.loads(json.dumps(analyze(root), default=float))
        (root / "summary.json").write_text(json.dumps(summary, indent=1))
        results.commit()
        return summary
    except Exception:
        return {"error": traceback.format_exc()}


@app.local_entrypoint()
def analysis(out: str = "../results/p3/dose_summary.json"):
    summary = run_analysis.remote()
    if "error" in summary:
        raise SystemExit(summary["error"])
    Path(out).write_text(json.dumps(summary, indent=1))
    print(f"saved {out}")
