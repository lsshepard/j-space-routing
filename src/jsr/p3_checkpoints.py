"""Evaluate trained P3 adapters on a saved balanced design."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from jsr.models import Handles, load_lens, load_model
from jsr.p3 import LAYERS, score_geography, score_set, summarize
from jsr.p3_data import ArithmeticDesign, Problem
from jsr.p3_geo import GeographyDesign
from jsr.projected_refit import ProjectedLens, bank_fidelity, fit_projected, geography_token_bank


def load_design(path: Path, *, geography=False) -> ArithmeticDesign | GeographyDesign:
    data = json.loads(path.read_text())
    if geography:
        return GeographyDesign.from_manifest(data)
    return ArithmeticDesign([Problem(**p) for p in data["fixed"]],
                            [Problem(**p) for p in data["varied"]],
                            {name: [Problem(**p) for p in problems]
                             for name, problems in data["evaluation"].items()})


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_named_lens(path):
    from jlens import JacobianLens

    return JacobianLens.load(str(path))


def adapter_digest(directory):
    digest = hashlib.sha256()
    for path in sorted(directory.glob("adapter_*")):
        if path.is_file():
            digest.update(path.name.encode())
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1 << 20), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def projection_path(directory, *, step, model, spec, texts, layers, token_ids, checkpoint=None):
    signature = {"method": "projected-jlens-v1", "prompts": texts, "layers": tuple(layers), "token_ids": token_ids,
                 "model": spec.hf_id, "revision": spec.model_revision, "dtype": str(next(model.parameters()).dtype)}
    if checkpoint is not None:
        signature["adapter"] = adapter_digest(checkpoint)
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    return Path(directory) / f"step-{step}-projected-{digest}.pt"


def evaluate_checkpoints(run_dir, *, refit=False, refit_prompts=100, fidelity_texts=30,
                         device=None, alternate_positions=False, batch_size=12, refit_method=None, corpus=None):
    from peft import PeftModel
    from jsr import refit as rf

    run = Path(run_dir)
    cfg = json.loads((run / "config.json").read_text())
    geography = cfg.get("balanced_geography", False)
    method = refit_method or ("projected" if geography else "dense")
    if method not in {"projected", "dense"} or (method == "projected" and not geography):
        raise ValueError("Projected refits currently support the balanced geography study")
    design = load_design(run / "split.json", geography=geography)
    score_family = score_geography if geography else score_set
    endpoint = cfg["steps"]
    layers = tuple(cfg.get("layers") or LAYERS)
    outputs = run / "causal_eval"
    outputs.mkdir(exist_ok=True)
    steps = [0] + sorted(int(p.name.removeprefix("ckpt-")) for p in run.glob("ckpt-*"))
    if endpoint not in steps:
        raise ValueError(f"Missing final checkpoint ckpt-{endpoint}")
    lens = load_lens(cfg["model"], "jlens")
    tests = {name: items for name, items in design.evaluation.items() if name != "development"}
    def entity(p):
        return p.country if geography else p.operands

    practiced = {entity(p): p.answer for p in design.fixed}
    fit_texts, validation_texts = [], []
    if refit:
        if corpus is None:
            all_texts = list(dict.fromkeys(rf.fit_prompts(refit_prompts + fidelity_texts + 50)))
            fit_texts = all_texts[:refit_prompts]
            validation_texts = all_texts[refit_prompts:refit_prompts + fidelity_texts]
        else:
            fit_texts, validation_texts = corpus["fit"], corpus["validation"]
        if (len(fit_texts) != refit_prompts or len(validation_texts) != fidelity_texts
                or len(set(fit_texts + validation_texts)) != refit_prompts + fidelity_texts):
            raise ValueError("Fit and fidelity require distinct passages of the requested sizes")
        save(outputs / "refit_corpus.json", {"fit": fit_texts, "validation": validation_texts})
        if method == "projected":
            cache_directory = run.parent / "shared_projection_cache"
            cache_directory.mkdir(exist_ok=True)

    def load(step):
        model, tok, spec = load_model(cfg["model"], device=device)
        if step:
            model = PeftModel.from_pretrained(model, str(run / f"ckpt-{step}"))
        return model.eval(), tok, spec

    def score(model, tok, spec, lens, name, items, *, position="cue", fixed_norms=None):
        rows = []
        presented = []
        for index, template in enumerate(design.test_templates if geography else (None,)):
            options = {"template": template} if template is not None else {}
            start = index * len(items)
            norms = None if fixed_norms is None else {k: v[start:start + len(items)] for k, v in fixed_norms.items()}
            rows.extend(score_family(model, tok, spec, lens, items, layers=layers, seed=cfg["split_seed"],
                                     position=position, fixed_norms=norms, batch_size=batch_size,
                                     readout=fixed_norms is None, **options))
            presented.extend(items)
        summary = summarize(rows)
        if name in ("held_multiplier", "held_operation"):
            distinguishable = [(item, row) for item, row in zip(presented, rows, strict=True)
                               if item.answer != practiced[entity(item)]]
            summary["practiced_answer_errors"] = sum(row["prediction"] == practiced[entity(item)]
                                                       for item, row in distinguishable)
            summary["distinguishable_practiced_answers"] = len(distinguishable)
        return {"summary": summary, "records": rows}

    reference_norms = {}
    for step in steps:
        model, tok, spec = load(step)
        record = {"step": step, "training_seed": cfg["seed"], "split_seed": cfg["split_seed"],
                  "condition": cfg["condition"], "layers": layers, "original": {}}
        for name, items in tests.items():
            result = score(model, tok, spec, lens, name, items)
            record["original"][name] = result
            if step == 0:
                reference_norms[name] = {(layer, k): [r["partners"][k]["layers"][layer]["norm"]["concept"]
                                                      for r in result["records"]]
                                         for layer in layers for k in range(2)}
        if step in (0, endpoint):
            if step == endpoint:
                record["fixed_norm"] = {name: score(model, tok, spec, lens, name, items,
                                                    fixed_norms=reference_norms[name])
                                        for name, items in tests.items()}
            if alternate_positions:
                record["other_positions"] = {pos: score(model, tok, spec, lens, "practiced",
                                                        tests["practiced"], position=pos)
                                             for pos in ("cue_end", "final")}
            if refit:
                record["validation"] = {"original_fidelity": rf.lens_fidelity(model, tok, lens,
                                                                               validation_texts, layers)}
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                model, tok, spec = load(step)
                record["refit_method"] = method
                if method == "projected":
                    token_ids = geography_token_bank(tok, design)
                    lens_path = projection_path(cache_directory if step == 0 else outputs, step=step,
                                                model=model, spec=spec, texts=fit_texts, layers=layers, token_ids=token_ids,
                                                checkpoint=run / f"ckpt-{step}" if step else None)
                    if lens_path.exists():
                        fitted = ProjectedLens.load(lens_path)
                    else:
                        fitted = fit_projected(model, tok, fit_texts, token_ids, source_layers=layers)
                        fitted.save(lens_path)
                    record["refit_bank_size"] = len(token_ids)
                else:
                    lens_path = outputs / f"step-{step}-jlens.pt"
                    if lens_path.exists():
                        fitted = read_named_lens(lens_path)
                    else:
                        fitted = rf.refit(model, tok, fit_texts, source_layers=layers, dim_batch=4)
                        fitted.save(str(lens_path))
                # The fitting wrapper can merge and freeze a PEFT adapter. Reload for scoring.
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                model, tok, spec = load(step)
                record["refit"] = {name: score(model, tok, spec, fitted, name, items)
                                   for name, items in tests.items()}
                if method == "projected":
                    from jsr.interventions import concept_directions

                    handles = Handles(model)
                    original_bank = ProjectedLens(token_ids, {l: concept_directions(
                        handles, lens, l, token_ids).cpu() for l in layers}, lens.n_prompts)
                    record["validation"]["original_bank_fidelity"] = bank_fidelity(
                        model, tok, original_bank, validation_texts, layers)
                    record["validation"]["refit_bank_fidelity"] = bank_fidelity(
                        model, tok, fitted, validation_texts, layers)
                else:
                    record["validation"]["refit_fidelity"] = rf.lens_fidelity(
                        model, tok, fitted, validation_texts, layers)
        save(outputs / f"step-{step}.json", record)
        print(f"Step {step}: {record['original']['practiced']['summary']['net_swap']:+.3f} net logits", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
