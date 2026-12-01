"""Measure the P3 refit on Modal without launching study jobs."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torch.nn.functional as F

from jsr.interventions import concept_directions
from jsr.models import Handles, load_model
from jsr.p3 import LAYERS, MODEL, item_effect, score_geography
from jsr.p3_geo import make_geography_design
from jsr.projected_refit import fit_projected, geography_token_bank
from jsr.refit import fit_prompts, refit


def timed(label, func):
    torch.cuda.synchronize()
    start = perf_counter()
    out = func()
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    print(f"{label}: {seconds:.2f}s", flush=True)
    return out, seconds


def dense_parity(model, tok, spec, texts, bank, problems):
    dense, dense_sec = timed("Full Jacobian", lambda: refit(model, tok, texts, source_layers=LAYERS, dim_batch=4))
    direct, direct_sec = timed("Projected directions", lambda: fit_projected(model, tok, texts, bank, source_layers=LAYERS))
    if dense.n_prompts != direct.n_prompts or direct.n_prompts != len(texts):
        raise RuntimeError("Dense and projected fit must score the same prompts")
    handles = Handles(model)
    cosines, relative_errors = [], []
    for layer in LAYERS:
        a = concept_directions(handles, dense, layer, bank)
        b = concept_directions(handles, direct, layer, bank)
        cosines.extend(F.cosine_similarity(a, b).cpu().tolist())
        relative_errors.extend(((a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-12)).cpu().tolist())
    dense_eval, d_eval_sec = timed("Dense swap evaluation", lambda: score_geography(model, tok, spec, dense, problems))
    fast_eval, f_eval_sec = timed("Projected swap evaluation", lambda: score_geography(model, tok, spec, direct, problems))
    if [(r['entity'], r['operation'], r['prediction']) for r in dense_eval] != [
            (r['entity'], r['operation'], r['prediction']) for r in fast_eval]:
        raise RuntimeError("Model behavior or item ordering changed between lens evaluations")
    changes = []
    for a, b in zip(dense_eval, fast_eval, strict=True):
        net = lambda row: item_effect(row, "concept") - item_effect(row, "random")
        changes.append({"country": a["entity"], "rule": a["operation"], "dense": net(a), "projected": net(b)})
    diffs = [abs(r['dense'] - r['projected']) for r in changes]
    metrics = {"dense_seconds": dense_sec, "projected_seconds": direct_sec,
               "speedup": dense_sec / direct_sec, "fit_prompts": direct.n_prompts, "tokens": len(bank),
               "direction_count": len(cosines), "min_cosine": min(cosines), "median_cosine": median(cosines),
               "max_relative_l2": max(relative_errors), "median_relative_l2": median(relative_errors),
               "swap_mean_abs_diff_logits": sum(diffs) / len(diffs), "swap_max_abs_diff_logits": max(diffs),
               "dense_eval_seconds": d_eval_sec, "projected_eval_seconds": f_eval_sec,
               "swap_differences": changes}
    thresholds = {"min_cosine": 0.999, "max_relative_l2": 0.03,
                  "swap_mean_abs_diff_logits": 0.05, "swap_max_abs_diff_logits": 0.20}
    metrics["thresholds"] = thresholds
    metrics["pass"] = (metrics["min_cosine"] >= thresholds["min_cosine"] and
                       all(metrics[k] <= thresholds[k] for k in thresholds if k != "min_cosine"))
    return metrics


def refit_benchmark():
    logging.basicConfig(level=logging.INFO)
    corpus = fit_prompts(30, cache=None)
    model, tok, spec = load_model(MODEL, device="cuda")
    design = make_geography_design(tok, 381)
    bank = geography_token_bank(tok, design)
    parity = dense_parity(model, tok, spec, corpus[:2], bank, design.evaluation["development"])
    # An expanded bank represents the higher end of the 72-country design.
    timing_bank = tuple(sorted(set(bank).union(range(1000, 1000 + 128 - len(bank)))))
    in_bank = set(timing_bank)
    if len(timing_bank) < 128:
        timing_bank += tuple(t for t in range(2000, 2200) if t not in in_bank)[:128-len(timing_bank)]
    fitted, timing_sec = timed("24 fit prompts, 128 token directions", lambda: fit_projected(
        model, tok, corpus[2:26], timing_bank, source_layers=LAYERS))
    evaluation = {name: items for name, items in design.evaluation.items() if name != "development"}
    _, eval_sec = timed("All checkpoint splits, one wording", lambda: {
        name: score_geography(model, tok, spec, fitted, items, readout=True) for name, items in evaluation.items()})
    return {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "model_revision": spec.model_revision,
            "base_parity": parity, "expanded_timing": {"seconds": timing_sec, "fit_prompts": fitted.n_prompts,
                "tokens": len(timing_bank), "layers": list(LAYERS)},
            "evaluation_timing": {"seconds": eval_sec, "prompts": sum(map(len, evaluation.values()))}}


def train_benchmark():
    from peft import PeftModel
    from jsr.train import TrainConfig, train

    logging.basicConfig(level=logging.INFO)
    with TemporaryDirectory(prefix="p3-timing-") as tmp:
        cfg = TrainConfig(model=MODEL, family="geography", balanced_geography=True, split_seed=381,
                          mode="practice", condition="resampled", steps=48, checkpoints=[48],
                          batch_size=16, log_every=4, out_dir=tmp, device="cuda")
        _, wall = timed("48-step training job", lambda: train(cfg))
        logs = [json.loads(l) for l in (Path(tmp) / "log.jsonl").read_text().splitlines()]
        steady = [r for r in logs if r['step'] >= 8]
        rates = [(b["elapsed_s"] - a["elapsed_s"]) / (b["step"] - a["step"])
                 for a, b in zip(steady, steady[1:])]
        model, tok, spec = load_model(MODEL, device="cuda")
        adapted = PeftModel.from_pretrained(model, str(Path(tmp) / "ckpt-48")).merge_and_unload().eval()
        design = make_geography_design(tok, 381)
        corpus = fit_prompts(2, cache=None)
        adapted_parity = dense_parity(adapted, tok, spec, corpus[:1], geography_token_bank(tok, design),
                                      design.evaluation["development"])
        return {"gpu": torch.cuda.get_device_name(0), "steps": cfg.steps, "batch_size": cfg.batch_size,
                "job_seconds": wall, "training_loop_seconds": logs[-1]["elapsed_s"],
                "seconds_per_step_after_warmup": median(rates), "step_block_seconds_per_step": rates,
                "first_training_loss": logs[0]["task_loss"], "final_training_loss": logs[-1]["task_loss"],
                "prompt_tokens": logs[-1]["prompt_tokens"], "answer_tokens": logs[-1]["answer_tokens"],
                "adapted_parity": adapted_parity}
