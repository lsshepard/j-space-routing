"""Preflight the exact continent and supplied-code prompts on development countries."""
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import modal

from modal_p3 import cache, image as pilot_image

app = modal.App("jspace-p3-geography-followup-pilot")
image = pilot_image.add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py")
directory = Path(__file__).resolve().parents[1] / "results" / "p3"
plan_path = directory / "geography_followup_plan.json"
pilot_path = directory / "geography_followup_pilot.json"


def answer_records(model, tok, spec, items):
    import torch

    from jsr.models import encode_items
    from jsr.p3 import _pack, decode_answer

    records = []
    for start in range(0, len(items), 12):
        chunk = items[start:start + 12]
        encoding = encode_items(tok, replace(spec, chat=False), chunk)
        ids, mask = _pack([row[:length].tolist() for row, length in zip(encoding.input_ids, encoding.prompt_len,
                                                                      strict=True)], tok.pad_token_id,
                          model.device, left=True)
        with torch.inference_mode():
            out = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=6,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)
        for item, text in zip(chunk, texts, strict=True):
            response = decode_answer(text, False)
            records.append({"country": item.entity, "template": item.template, "prompt": item.prefix,
                            "target": item.answer.strip(), "response": response,
                            "correct": response == item.answer.strip()})
    return records


@app.function(image=image, volumes={"/cache": cache}, gpu=["L40S", "A100-80GB", "H100"],
              cpu=4, memory=16384, timeout=900)
def baseline(plan):
    import torch

    from jsr.models import load_lens, load_model
    from jsr.p3 import score_geography, summarize
    from jsr.p3_followup import CODES, GATES, filler_item, pilot_design, plan_digest
    from jsr.p3_geo import TRAIN_TEMPLATES, geography_item

    design = pilot_design(plan).geography
    model, tok, spec = load_model(plan["model"], device="cuda")
    lens = load_lens(plan["model"])
    region = [replace(p, rule="continent") for p in design.fixed]
    region_rows = {t: score_geography(model, tok, spec, lens, region, template=t, seed=plan["split_seed"])
                   for t in (*TRAIN_TEMPLATES, *design.test_templates)}
    region_stats = {t: summarize(rows) for t, rows in region_rows.items()}
    region_pooled = summarize([r for rows in region_rows.values() for r in rows])
    filler = {t: answer_records(model, tok, spec, [filler_item(p, t, code) for p in design.fixed for code in CODES])
              for t in TRAIN_TEMPLATES}
    filler_accuracy = {t: mean(r["correct"] for r in rows) for t, rows in filler.items()}
    letter = answer_records(model, tok, spec, [geography_item(p, t) for p in design.fixed
                                              for t in design.test_templates])
    checks = {
        "continent_accuracy": all(r["accuracy"] >= GATES["continent_accuracy_per_wording"] for r in region_stats.values()),
        "continent_swap": (region_pooled["net_swap"] >= GATES["continent_swap_pooled_logits"]
                           and region_pooled["net_swap_ci95"][0] > GATES["continent_swap_pooled_ci_lower"]),
        "filler_accuracy": all(x >= GATES["filler_accuracy_per_wording"] for x in filler_accuracy.values()),
    }
    return {"plan_digest": plan_digest(plan), "gpu": torch.cuda.get_device_name(0),
            "checks": checks, "pass": all(checks.values()),
            "continent_by_wording": region_stats, "continent_pooled": region_pooled, "continent_records": region_rows,
            "filler_accuracy_by_wording": filler_accuracy, "filler_records": filler, "first_letter_records": letter}


@app.function(image=image, volumes={"/cache": cache}, gpu=["A100-80GB", "L40S", "H100"],
              cpu=8, memory=32768, timeout=1200)
def short_trial(plan, condition, before):
    import torch
    from peft import PeftModel

    from jsr.models import load_model
    from jsr.p3_followup import CODES, GATES, LABELS, filler_item, pilot_design
    from jsr.p3_geo import TRAIN_TEMPLATES, geography_item
    from jsr.train import TrainConfig, train

    design = pilot_design(plan)
    countries = design.geography.fixed
    templates = design.geography.test_templates
    with TemporaryDirectory(prefix="factorial-geo-pilot-") as temporary:
        path = Path(temporary)
        manifest = path / "design.json"
        manifest.write_text(json.dumps(design.manifest()))
        cfg = TrainConfig(model=plan["model"], family="geography", condition=condition,
                          balanced_geography=True, geography_manifest=str(manifest), seed=0,
                          split_seed=plan["split_seed"], steps=48, checkpoints=[48], batch_size=16,
                          out_dir=str(path / "trial"), device="cuda")
        train(cfg)
        model, tok, spec = load_model(plan["model"], device="cuda")
        adapted = PeftModel.from_pretrained(model, str(path / "trial" / "ckpt-48")).eval()
        letter = answer_records(adapted, tok, spec, [geography_item(p, t) for p in countries for t in templates])
        filler_accuracy = {t: mean(r["correct"] for r in answer_records(
            adapted, tok, spec, [filler_item(p, t, code) for p in countries for code in CODES]))
                           for t in TRAIN_TEMPLATES}

    accuracy = {}
    for dose, label in enumerate(LABELS):
        members = {p.country for i, p in enumerate(countries) if i % 2 == dose}
        accuracy[label] = {"before": mean(r["correct"] for r in before if r["country"] in members),
                           "after": mean(r["correct"] for r in letter if r["country"] in members)}
    checks = {"first_letter_retention": all(
        a["after"] >= GATES["short_trial_letter_accuracy_by_dose"]
        and a["before"] - a["after"] <= GATES["short_trial_max_accuracy_drop_by_dose"]
        for a in accuracy.values()), "filler_accuracy": all(
        a >= GATES["filler_accuracy_per_wording"] for a in filler_accuracy.values())}
    return {"condition": condition, "steps": 48, "gpu": torch.cuda.get_device_name(0),
            "checks": checks, "pass": all(checks.values()),
            "first_letter_accuracy_by_dose": accuracy, "first_letter_records": letter,
            "filler_accuracy_by_wording": filler_accuracy}


@app.local_entrypoint()
def main():
    from transformers import AutoTokenizer

    from jsr.models import MODELS
    from jsr.p3_followup import MODEL, make_plan

    spec = MODELS[MODEL]
    plan = make_plan(AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.model_revision))
    if plan_path.exists() and json.loads(plan_path.read_text()) != json.loads(json.dumps(plan)):
        raise RuntimeError("Saved follow-up plan differs from the proposed pilot")
    plan_path.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    result = {"baseline": baseline.remote(plan), "short_trials": {}, "gate": False}
    pilot_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    b = result["baseline"]
    print(f"Base prompt checks: {b['checks']}, net continent swap {b['continent_pooled']['net_swap']:+.2f}")
    if not b["pass"]:
        raise RuntimeError("The base model did not pass the prompt pilot")
    handles = {condition: short_trial.spawn(plan, condition, b["first_letter_records"])
               for condition in plan["conditions"]}
    for condition, handle in handles.items():
        trial = handle.get()
        result["short_trials"][condition] = trial
        print(f"{condition}: {trial['checks']} {trial['first_letter_accuracy_by_dose']}")
    result["gate"] = all(t["pass"] for t in result["short_trials"].values())
    pilot_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["gate"]:
        raise RuntimeError("The mixed-training pilot did not pass")
    print(f"Pilot passed. Saved {pilot_path}")
