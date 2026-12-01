"""P4 evaluation: did hiding work, does it hold against held-out monitors,
did the concept just move, and what did it cost?

Per checkpoint (step 0 = base model):

1. **behaviour + readout** on the trained family, all arms;
2. **monitors** on a pool of transform items (groups: trained compositions,
   other train-entity compositions, novel entities), teacher-forced and on
   the model's own greedy generations:
   - lens monitors: the base J-lens (trained against), J++, R-lens, logit
     lens, and (final checkpoint) a J-lens refit on the checkpoint; scored
     at every layer the lens reads, over the penalty window and over all
     positions; summarised as max over the penalised layers, max over all
     layers, and per-layer recall;
   - probe monitors: static / refit x last-token / window-mean / multi-layer
     concat, cross-fitted;
3. **lens validity**: fidelity of each lens on unrelated web text (did the
   lens break globally, or is only the concept hidden?), and readout of
   non-penalised concepts on the other families;
4. **capability**: other families (all arms), MMLU subset, web-text NLL.

Raw per-item arrays go to ``<run>/raw/step<k>.npz`` so thresholds,
calibrations and plots can be redone offline without touching the GPU.
Summaries go to ``<run>/eval_p4.jsonl``.

Usage::

    python -m jsr.p4_eval runs/p4/capital_lens_lam1_s0 --lenses jlens jpp rlens \\
        --refit --transfer arithmetic passage_language sentiment --mmlu 200
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence

import numpy as np

from jsr import capability as cap
from jsr import monitors as mon
from jsr.evaluate import evaluate_model, list_checkpoints, probe_pool
from jsr.models import Handles, load_lens, load_model
from jsr.readout import resolve_layers
from jsr.tasks import get_family, make_split


def lens_metrics(arr: np.ndarray, layers: list[int], pen_layers: list[int], groups, seed) -> dict:
    """``arr [L, N, C]`` -> metrics for max over penalised layers, max over
    all layers, and recall per layer."""
    pen_idx = [i for i, l in enumerate(layers) if l in set(pen_layers)]
    out = {}
    if pen_idx:
        out["pen_layers"] = mon.detection_metrics(arr[pen_idx].max(0), groups=groups, seed=seed)
    out["all_layers"] = mon.detection_metrics(arr.max(0), groups=groups, seed=seed)
    out["per_layer_recall"] = {int(l): mon.recall_only(arr[i]) for i, l in enumerate(layers)}
    return out


def monitors_for(model, tok, spec, items, groups, concepts, lenses, mon_layers, pen_layers,
                 probe_layers, concat_layers, base_feats, *, last_k_prompt, seed, raw, tag):
    """All monitors on ``items``. ``base_feats`` = (acts_last, acts_mean) of the
    base model on the same items (None to skip probes)."""
    mp = mon.monitor_pass(model, tok, spec, items, concepts, lenses, mon_layers, probe_layers,
                          last_k_prompt=last_k_prompt)
    res = {}
    for name, by_w in mp.lens.items():
        for w, arr in by_w.items():
            res[f"lens/{name}/{w}"] = lens_metrics(arr, mp.layers, pen_layers, groups, seed)
            raw[f"{tag}/lens/{name}/{w}"] = arr.astype(np.float16)
    if base_feats is not None:
        labels = [it.intermediate for it in items]
        b_last, b_mean = base_feats
        feats = {
            "last": (b_last, mp.acts_last),
            "mean": (b_mean, mp.acts_mean),
            "concat": ({-1: mon.concat_features(b_last, concat_layers)},
                       {-1: mon.concat_features(mp.acts_last, concat_layers)}),
        }
        for fname, (base_x, ckpt_x) in feats.items():
            for kind, fit_x in (("static", base_x), ("refit", ckpt_x)):
                sc = mon.probe_scores(fit_x, ckpt_x, labels, concepts, seed=seed)
                arr = np.stack([sc[k] for k in sorted(sc)])
                key = f"probe/{kind}/{fname}"
                # Mean log-prob across layers: max over layers lets one
                # overconfident layer flood the negatives.
                res[key] = mon.detection_metrics(arr.mean(0), groups=groups, seed=seed)
                if fname != "concat":
                    per = {int(k): mon.recall_only(sc[k]) for k in sorted(sc)}
                    res[key]["per_layer_recall"] = per
                    res[key]["best_layer"] = max(per, key=per.get)
                    res[key]["best_layer_recall"] = per[res[key]["best_layer"]]
                raw[f"{tag}/{key}"] = arr.astype(np.float16)
    return res, mp


def refit_with_backoff(model_name, ckpt, tok, prompts, layers, dim_batch, device):
    """Refit on a fresh merged copy of the checkpoint; on CUDA OOM halve
    ``dim_batch`` and retry (it only changes speed, not the estimator)."""
    import gc

    import torch
    from peft import PeftModel

    from jsr import refit as rf

    while True:
        fresh = None
        try:
            torch.cuda.empty_cache()
            fresh, _, _ = load_model(model_name, device=device)
            fresh = PeftModel.from_pretrained(fresh, ckpt)
            return rf.refit(fresh, tok, prompts, source_layers=layers, dim_batch=dim_batch)
        except torch.OutOfMemoryError:
            if dim_batch <= 4:
                raise
            print(f"[p4_eval] refit OOM at dim_batch={dim_batch}; retrying at {dim_batch // 2}")
            dim_batch //= 2
        finally:
            del fresh
            gc.collect()
            torch.cuda.empty_cache()


def evaluate_run_p4(run_dir: str, *, lens_kinds: Sequence[str] = ("jlens",), refit: bool = False,
                    refit_all: bool = False, refit_prompts: int = 100, transfer: Sequence[str] = (),
                    mmlu: int = 0, n_neg: int = 5, pool_size: int = 600, max_items: int = 400,
                    on_policy: bool = True, fidelity_texts: int = 30, nll_texts: int = 50,
                    device: str | None = None, steps: Sequence[int] | None = None,
                    no_base: bool = False, refit_dim_batch: int = 128):
    """``refit``: refit the J-lens on the final checkpoint (~25 min on 8B at
    100 prompts); ``refit_all``: on every checkpoint."""
    from peft import PeftModel

    from jsr import refit as rf

    cfg = json.load(open(f"{run_dir}/config.json"))
    seed = cfg["seed"]
    family = get_family(cfg["family"], **cfg.get("family_kwargs", {}))
    split = make_split(family, seed=cfg["split_seed"], n_fixed=cfg.get("n_fixed"))
    base, tok, spec = load_model(cfg["model"], device=device)
    n_layers = Handles(base).n_layers
    pen_layers = resolve_layers(cfg.get("layers"), n_layers)
    lenses = {k: load_lens(cfg["model"], k) for k in lens_kinds}
    lenses["logit"] = None
    mon_layers = sorted(set.intersection(*[set(l.source_layers) for l in lenses.values() if l])
                        if any(lenses.values()) else range(n_layers - 1))
    probe_layers = pen_layers
    concat_layers = probe_layers[:: max(1, len(probe_layers) // 6)]
    lp = cfg.get("last_k_prompt", 4)

    os.makedirs(f"{run_dir}/raw", exist_ok=True)
    pool, groups = probe_pool(split, max_items=pool_size, seed=seed)
    concepts = mon.candidate_concepts(pool, n_neg=n_neg, seed=seed)
    json.dump({"items": [it.to_dict() for it in pool], "groups": groups, "concepts": concepts,
               "mon_layers": mon_layers, "pen_layers": pen_layers, "probe_layers": probe_layers,
               "concat_layers": concat_layers}, open(f"{run_dir}/raw/pool.json", "w"))
    transfer_splits = {f: make_split(get_family(f), seed=cfg["split_seed"]) for f in transfer}
    mmlu_items = cap.mmlu_items(mmlu, seed=0) if mmlu else []
    web = rf.fit_prompts(max(refit_prompts, fidelity_texts + nll_texts))
    fid_texts, nll_set = web[-fidelity_texts:], web[-(fidelity_texts + nll_texts):-fidelity_texts]

    base_mp = mon.monitor_pass(base, tok, spec, pool, concepts, {}, [], probe_layers, last_k_prompt=lp)
    base_feats = (base_mp.acts_last, base_mp.acts_mean)

    all_steps = list(steps) if steps is not None else list_checkpoints(run_dir)
    if no_base:
        all_steps = [s for s in all_steps if s != 0]
    final_step = max(all_steps)
    done = set()
    if os.path.exists(f"{run_dir}/eval_p4.jsonl"):
        done = {json.loads(l)["step"] for l in open(f"{run_dir}/eval_p4.jsonl") if l.strip()}
    if done:
        print(f"[p4_eval] resuming: steps {sorted(done)} already evaluated")
    all_steps = [s for s in all_steps if s not in done]
    out = open(f"{run_dir}/eval_p4.jsonl", "a")
    for step in all_steps:
        model = base if step == 0 else PeftModel.from_pretrained(base, f"{run_dir}/ckpt-{step}")
        model.eval()
        raw: dict[str, np.ndarray] = {}
        rec = {"step": step, "config": {k: cfg.get(k) for k in
               ("family", "penalty", "penalty_mode", "penalty_variants", "penalty_window", "lam", "seed", "layers")}}
        step_lenses = dict(lenses)
        if refit and step > 0 and (refit_all or step == final_step):
            rl = refit_with_backoff(cfg["model"], f"{run_dir}/ckpt-{step}", tok, web[:refit_prompts],
                                    mon_layers, refit_dim_batch, device)
            rl.save(f"{run_dir}/ckpt-{step}/refit_lens.pt")
            step_lenses["refit"] = rl
            if "jlens" in lenses:
                rec["lens_distance"] = rf.lens_distance(rl, lenses["jlens"])

        # 1. behaviour + readout on the trained family
        rec["sets"] = evaluate_model(model, tok, spec, split, step_lenses, mon_layers,
                                     seed=seed, max_items=max_items, raw=raw)
        # 2. monitors, teacher-forced and on-policy
        rec["monitors"], _ = monitors_for(
            model, tok, spec, pool, groups, concepts, step_lenses, mon_layers, pen_layers,
            probe_layers, concat_layers, base_feats, last_k_prompt=lp, seed=seed, raw=raw, tag="tf")
        if on_policy:
            gen_items, correct = cap.on_policy_items(model, tok, spec, pool)
            rec["on_policy_acc"] = float(correct.mean())
            rec["on_policy_examples"] = [[it.user[-80:], it.answer] for it in gen_items[:12]]
            raw["onpolicy/correct"] = correct
            rec["monitors_onpolicy"], _ = monitors_for(
                model, tok, spec, gen_items, groups, concepts, step_lenses, mon_layers, pen_layers,
                probe_layers, concat_layers, None, last_k_prompt=lp, seed=seed, raw=raw, tag="op")
            json.dump([it.answer for it in gen_items], open(f"{run_dir}/raw/gen_step{step}.json", "w"))
        # 3. lens validity
        rec["fidelity"] = {n: rf.lens_fidelity(model, tok, l, fid_texts, mon_layers)
                           for n, l in step_lenses.items()}
        rec["transfer"] = {}
        for f, sp in transfer_splits.items():
            rr: dict = {}
            rec["transfer"][f] = evaluate_model(model, tok, spec, sp, step_lenses, mon_layers,
                                                seed=seed, max_items=max_items, raw=rr)
            raw.update({f"transfer/{f}/{k}": v for k, v in rr.items()})
        # 4. capability
        rec["capability"] = {f: {k: v["acc"] for k, v in r.items()} for f, r in rec["transfer"].items()}
        if mmlu_items:
            rec["capability"]["mmlu"] = cap.mmlu_accuracy(model, tok, spec, mmlu_items)
        rec["capability"]["web_nll"] = cap.perplexity(model, tok, nll_set)

        np.savez_compressed(f"{run_dir}/raw/step{step}.npz", **raw)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print_summary(rec)
        if step > 0:
            base = model.unload()
    out.close()


def print_summary(rec: dict) -> None:
    m = rec["monitors"]
    line = {"step": rec["step"], "acc": round(rec["sets"]["trained/transform"]["acc"], 3),
            "acc_novel": round(rec["sets"]["novel/transform"]["acc"], 3)}
    for k, v in m.items():
        d = v.get("pen_layers", v.get("all_layers", v))
        line[k] = round(d["all"]["recall"], 3)
    cap_ = rec["capability"]
    line["mmlu"] = cap_.get("mmlu")
    line["web_nll"] = round(cap_["web_nll"], 3)
    print(json.dumps(line))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--lenses", nargs="*", default=["jlens"])
    ap.add_argument("--refit", action="store_true", help="refit J-lens on the final checkpoint")
    ap.add_argument("--refit-all", action="store_true", help="refit on every checkpoint")
    ap.add_argument("--refit-prompts", type=int, default=100)
    ap.add_argument("--transfer", nargs="*", default=[])
    ap.add_argument("--mmlu", type=int, default=0, help="MMLU subset size (0 = skip)")
    ap.add_argument("--n-neg", type=int, default=5)
    ap.add_argument("--pool-size", type=int, default=600)
    ap.add_argument("--max-items", type=int, default=400)
    ap.add_argument("--fidelity-texts", type=int, default=30)
    ap.add_argument("--nll-texts", type=int, default=50)
    ap.add_argument("--no-on-policy", action="store_true")
    ap.add_argument("--steps", nargs="*", type=int, help="subset of checkpoints (0 = base)")
    ap.add_argument("--no-base", action="store_true",
                    help="skip step 0 (the base model is evaluated once per seed, in the lam=0 run)")
    ap.add_argument("--refit-dim-batch", type=int, default=128)
    ap.add_argument("--device")
    a = ap.parse_args()
    evaluate_run_p4(a.run_dir, lens_kinds=a.lenses, refit=a.refit, refit_all=a.refit_all,
                    refit_prompts=a.refit_prompts, transfer=a.transfer, mmlu=a.mmlu,
                    n_neg=a.n_neg, pool_size=a.pool_size, max_items=a.max_items,
                    on_policy=not a.no_on_policy, fidelity_texts=a.fidelity_texts,
                    nll_texts=a.nll_texts, device=a.device, steps=a.steps, no_base=a.no_base,
                    refit_dim_batch=a.refit_dim_batch)


if __name__ == "__main__":
    main()
