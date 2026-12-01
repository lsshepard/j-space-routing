"""Deploy and launch the P3 geography study in the school Modal workspace."""
from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from modal_p3 import cache, image as pilot_image

APP = "jspace-p3-geography-study"
FOLLOWUP_APP = "jspace-p3-geography-followup"
VOLUME = "jspace-p3-study-results"
app = modal.App(APP)
image = pilot_image.add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py")
results = modal.Volume.from_name(VOLUME, create_if_missing=True)
mount = Path("/study")
volumes = {"/cache": cache, str(mount): results}
retry = modal.Retries(max_retries=1, initial_delay=10.0)


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


@app.function(image=image, volumes=volumes, gpu=["H100", "A100-80GB", "L40S"], cpu=8, memory=32768,
              timeout=1800, scaledown_window=30, max_containers=1, retries=retry)
def prepare(study_id):
    import torch

    from jsr.models import load_model
    from jsr.p3_checkpoints import projection_path
    from jsr.p3_geo import GeographyDesign
    from jsr.projected_refit import fit_projected, geography_token_bank
    from jsr.refit import fit_prompts

    root = mount / study_id
    plan = read_json(root / "plan.json")
    corpus_path = root / "refit_corpus.json"
    if corpus_path.exists():
        corpus = read_json(corpus_path)
    else:
        fit, end = plan["refit_passages"], plan["refit_passages"] + plan["fidelity_passages"]
        passages = list(dict.fromkeys(fit_prompts(end + 50, cache=None)))
        if len(passages) < end:
            raise RuntimeError("Could not obtain enough distinct WikiText passages")
        corpus = {"fit": passages[:fit], "validation": passages[fit:end]}
        write_json(corpus_path, corpus)
    model, tok, spec = load_model(plan["model"], device="cuda")
    designs = [GeographyDesign.from_manifest(m) for m in plan["manifest"]]
    banks = [geography_token_bank(tok, design) for design in designs]
    if any(bank != banks[0] for bank in banks[1:]):
        raise RuntimeError("Counterbalanced designs require the same refit bank")
    model_revision = getattr(model.config, "_commit_hash", None) or spec.model_revision
    if (model_revision, spec.lens_revision) != (plan["model_revision"], plan["lens_revision"]):
        raise RuntimeError("Model or lens revision differs from the study plan")
    directory = root / "shared_projection_cache"
    directory.mkdir(exist_ok=True)
    path = projection_path(directory, step=0, model=model, spec=spec, texts=corpus["fit"],
                           layers=plan["layers"], token_ids=banks[0])
    if not path.exists():
        fitted = fit_projected(model, tok, corpus["fit"], banks[0], source_layers=plan["layers"])
        if fitted.n_prompts != plan["refit_passages"]:
            raise RuntimeError("Refit skipped one or more passages in the common corpus")
        fitted.save(path)
    versions = {package: importlib.metadata.version(package)
                for package in ("torch", "transformers", "peft", "jlens", "datasets")}
    runtime = {"versions": versions, "gpu": torch.cuda.get_device_name(0), "bank_tokens": len(banks[0]),
               "refit_cache": path.name}
    write_json(root / "runtime.json", runtime)
    results.commit()
    return runtime


@app.function(image=image, volumes=volumes, gpu=["A100-80GB", "H100", "L40S"], cpu=8, memory=32768,
              timeout=3600, scaledown_window=45, max_containers=4, retries=retry)
def run_job(study_id, job):
    from shutil import copytree

    import torch

    from jsr.p3_checkpoints import evaluate_checkpoints
    from jsr.p3_study import PROMPTS_PER_SWEEP, job_name
    from jsr.train import TrainConfig, train

    root = mount / study_id
    plan = read_json(root / "plan.json")
    sweep_sizes = plan.get("prompts_per_sweep", PROMPTS_PER_SWEEP)
    name = job_name(job)
    run = root / name
    run.mkdir(exist_ok=True)
    status_path = run / "status.json"
    prior = read_json(status_path) if status_path.exists() else {}
    if prior.get("state") == "complete":
        return prior
    status = {**job, "run": name, "gpu": torch.cuda.get_device_name(0)}

    if not prior.get("training_complete", False):
        write_json(status_path, {**status, "state": "training"})
        results.commit()
        with TemporaryDirectory(prefix=name + "-") as temporary:
            cfg = TrainConfig(model=plan["model"], family="geography", condition=job["condition"],
                              balanced_geography=True, geography_manifest=str(root / f"assignment-{job['assignment']}.json"),
                              seed=job["seed"], split_seed=plan["split_seed"], steps=plan["checkpoints"][-1],
                              checkpoints=plan["checkpoints"], layers=plan["layers"], batch_size=plan["batch_size"],
                              out_dir=temporary, device="cuda")
            train(cfg)
            for step in plan["checkpoints"]:
                if not (Path(temporary) / f"ckpt-{step}" / "adapter_model.safetensors").is_file():
                    raise RuntimeError(f"Checkpoint {step} did not save adapter weights")
            copytree(temporary, run, dirs_exist_ok=True)

    status.update(state="evaluating", training_complete=True)
    write_json(status_path, status)
    results.commit()
    evaluate_checkpoints(run, refit=True, refit_prompts=plan["refit_passages"], fidelity_texts=plan["fidelity_passages"],
                         device="cuda", alternate_positions=True, corpus=read_json(root / "refit_corpus.json"))
    for step in (0, *plan["checkpoints"]):
        checkpoint = read_json(run / "causal_eval" / f"step-{step}.json")
        observed = {test: len(values["records"]) for test, values in checkpoint["original"].items()}
        if observed != sweep_sizes:
            raise RuntimeError(f"Checkpoint {step} evaluated a different prompt set: {observed}")
        if step in (0, plan["checkpoints"][-1]):
            refitted = {test: len(values["records"]) for test, values in checkpoint["refit"].items()}
            if refitted != sweep_sizes or checkpoint["refit_method"] != "projected":
                raise RuntimeError(f"Checkpoint {step} did not complete the matched projected evaluation")
    status["state"] = "complete"
    write_json(status_path, status)
    results.commit()
    return status


@app.function(image=image, volumes={str(mount): results}, cpu=2, memory=4096,
              timeout=12 * 3600, scaledown_window=10, max_containers=1, retries=retry)
def run_study(plan):
    from jsr.p3_followup import STUDY_ID as FOLLOWUP_ID
    from jsr.p3_study import STUDY_ID, analyze_primary, job_name

    study_id = plan["study_id"]
    if study_id not in {STUDY_ID, FOLLOWUP_ID} or plan.get("development_gate") is not True:
        raise ValueError("The frozen study must pass the development gate before launch")
    root = mount / study_id
    root.mkdir(exist_ok=True)
    plan_path = root / "plan.json"
    status_path = root / "status.json"
    report = read_json(status_path) if status_path.exists() else {}
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise ValueError("The study already has a different frozen plan")
        if report.get("state") == "complete":
            return report
    else:
        write_json(plan_path, plan)
        for i, manifest in enumerate(plan["manifest"]):
            write_json(root / f"assignment-{i}.json", manifest)
    if "runtime" not in report:
        write_json(status_path, {"state": "preparing", "planned": len(plan["jobs"])})
        results.commit()
        try:
            runtime = prepare.remote(study_id)
        except Exception as error:
            write_json(status_path, {"state": "preparation_failed", "error": str(error)})
            results.commit()
            raise
        report = {"state": "running", "runtime": runtime, "planned": len(plan["jobs"]),
                  "jobs": {}, "completed": [], "failed": {}}
        write_json(status_path, report)
        results.commit()
    for name in report["failed"]:
        report["jobs"].pop(name, None)
    report.update(state="running", failed={})

    if study_id == FOLLOWUP_ID:
        phases = (("all_seeds", plan["jobs"]),)
    else:
        phases = (("validation_seed", plan["jobs"][:3]), ("remaining_seeds", plan["jobs"][3:]))
    for phase, jobs in phases:
        pending = {job_name(job): job for job in jobs if job_name(job) not in report["completed"]}
        calls = {}
        for name, job in pending.items():
            if name in report["jobs"]:
                calls[name] = modal.FunctionCall.from_id(report["jobs"][name])
            else:
                calls[name] = run_job.spawn(study_id, job)
                report["jobs"][name] = calls[name].object_id
            report["phase"] = phase
            write_json(status_path, report)
            results.commit()
        print(f"Phase {phase}: {len(calls)} cloud jobs to monitor", flush=True)
        for name, call in calls.items():
            try:
                call.get()
                report["completed"].append(name)
            except Exception as error:
                report["failed"][name] = f"{type(error).__name__}: {error}"
            write_json(status_path, report)
            results.commit()
        if report["failed"]:
            break
    if report["failed"]:
        report["state"] = "jobs_failed"
    else:
        results.reload()
        try:
            if study_id == FOLLOWUP_ID:
                from jsr.p3_factorial_analysis import analyze_factorial as analyze_primary

            write_json(root / "primary_analysis.json", analyze_primary(root, plan))
            report["state"] = "complete"
        except Exception as error:
            report.update(state="analysis_failed", error=f"{type(error).__name__}: {error}")
    write_json(status_path, report)
    results.commit()
    return report


def launch():
    import hashlib

    from transformers import AutoTokenizer

    from jsr.models import MODELS
    from jsr.p3_study import MODEL, make_plan

    directory = Path(__file__).resolve().parents[1] / "results" / "p3"
    preflight = (directory / "geography_study_preflight.json").read_bytes()
    checked = json.loads(preflight)
    launch_path = directory / "geography_study_launch.json"
    if launch_path.exists():
        raise RuntimeError(f"Study already submitted. See {launch_path}")
    spec = MODELS[MODEL]
    if checked.get("gate") is not True or (checked["model_revision"], checked["lens_revision"]) != (
            spec.model_revision, spec.lens_revision):
        raise RuntimeError("Development gate did not pass for the pinned model and lens")
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.model_revision)
    plan = make_plan(tok)
    expected_development = {(p["country"], p["rule"]) for p in plan["manifest"][0]["evaluation"]["development"]}
    if set(checked["records"]) != {"0", "1", "2", "3"} or any(
            {(r["entity"], r["operation"]) for r in rows} != expected_development
            for rows in checked["records"].values()):
        raise RuntimeError("The study plan differs from the approved development prompt set")
    plan.update(development_gate=True, preflight_sha256=hashlib.sha256(preflight).hexdigest())
    plan = json.loads(json.dumps(plan, allow_nan=False))
    write_json(directory / "geography_study_plan.json", plan)
    call = modal.Function.from_name(APP, "run_study").spawn(plan)
    launch_record = {"study_id": plan["study_id"], "app": APP, "controller_call_id": call.object_id,
                     "volume": VOLUME, "runs": len(plan["jobs"])}
    write_json(launch_path, launch_record)
    print(json.dumps(launch_record, indent=2))


def launch_followup():
    import hashlib
    from dataclasses import replace
    from itertools import product

    from jsr.p3_followup import CODES, filler_item, pilot_design, plan_digest
    from jsr.p3_geo import TRAIN_TEMPLATES, geography_item

    directory = Path(__file__).resolve().parents[1] / "results" / "p3"
    plan = read_json(directory / "geography_followup_plan.json")
    pilot_path = directory / "geography_followup_pilot.json"
    checked = read_json(pilot_path)
    launch_path = directory / "geography_followup_launch.json"
    if launch_path.exists():
        raise RuntimeError(f"Study already submitted. See {launch_path}")
    base, trials = checked["baseline"], checked["short_trials"]
    if not (checked["gate"] and base["pass"] and base["plan_digest"] == plan_digest(plan)
            and len(trials) == plan["validation_jobs"] and set(trials) == set(plan["conditions"])
            and all(trial["pass"] for trial in trials.values())):
        raise RuntimeError("The frozen study requires a passing prompt and mixed-training pilot")
    design = pilot_design(plan).geography
    for template in (*TRAIN_TEMPLATES, *design.test_templates):
        continent = [geography_item(replace(p, rule="continent"), template) for p in design.fixed]
        if [i.prefix for i in continent] != [r["prompt"] for r in base["continent_records"][str(template)]]:
            raise RuntimeError("Continent prompts changed after the pilot")
    for template in TRAIN_TEMPLATES:
        fillers = [filler_item(p, template, code) for p, code in product(design.fixed, CODES)]
        if [i.prefix for i in fillers] != [r["prompt"] for r in base["filler_records"][str(template)]]:
            raise RuntimeError("Filler prompts changed after the pilot")
    plan.update(development_gate=True, preflight_sha256=hashlib.sha256(pilot_path.read_bytes()).hexdigest())
    call = modal.Function.from_name(FOLLOWUP_APP, "run_study").spawn(plan)
    launched = {"study_id": plan["study_id"], "app": FOLLOWUP_APP, "controller_call_id": call.object_id,
                "volume": VOLUME, "runs": len(plan["jobs"])}
    write_json(launch_path, launched)
    print(json.dumps(launched, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", action="store_true")
    if parser.parse_args().followup:
        launch_followup()
    else:
        launch()
