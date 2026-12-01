"""Per-checkpoint evaluation battery for P3 and P4.

For each eval set (trained compositions, novel entities; transform / report /
automatic arms) and each checkpoint, one forward pass per batch gives:

- behaviour: teacher-forced exact match and answer log-prob;
- readout: best rank of the intermediate over the layer band, under each lens
  (base J-lens, refit J-lens, J++, logit lens...);
- probes (on a shared pool of transform items, cross-fitted so no item is
  scored by a probe that saw it): static probes fit on base-model
  activations and applied frozen to the checkpoint, and probes refit on the
  checkpoint's own activations.

Together these separate P3's four outcomes:

=================  ========  ===========  ============  =========
outcome            accuracy  base lens    refit lens    probe
=================  ========  ===========  ============  =========
gone               high      absent       absent        chance
present, unused    high      present      present       high      (needs swap test)
stale lens         high      absent       present       high
moved out of J     high      absent       absent        high
=================  ========  ===========  ============  =========

"present but unused" needs the causal swap/ablation (``interventions.py``,
P0). Until those exist, those columns are left out.

Usage::

    python -m jsr.evaluate runs/p3/capital_fixed_s0 [--refit] [--lenses jlens jpp] \
        [--transfer arithmetic sentiment]
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence

import numpy as np
import torch

from jsr.models import Handles, answer_logprobs, capture, encode_items, load_lens, load_model
from jsr.probes import label_encode
from jsr.readout import concept_ranks, default_band, token_variants
from jsr.tasks import Item, Split, get_family, make_split


@torch.no_grad()
def forward_items(model, tok, spec, items: Sequence[Item], layers: Sequence[int],
                  *, batch_size: int = 16):
    """Run items; return ``(exact[N], logprob[N], acts{layer: [N, d]})`` with
    acts at the last prompt position."""
    handles = Handles(model)
    device = next(model.parameters()).device
    exact, lps, acts = [], [], {l: [] for l in layers}
    for i in range(0, len(items), batch_size):
        batch = encode_items(tok, spec, items[i : i + batch_size]).to(device)
        with capture(handles, layers) as store:
            logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                           use_cache=False).logits
        lp, ex = answer_logprobs(logits, batch)
        exact.append(ex.cpu())
        lps.append(lp.cpu())
        rows = torch.arange(len(items[i : i + batch_size]), device=device)
        for l in layers:
            acts[l].append(store[l][rows, batch.last_prompt_pos].float().cpu())
    return torch.cat(exact), torch.cat(lps), {l: torch.cat(v) for l, v in acts.items()}


def readout_summary(ranks: torch.Tensor, layers: Sequence[int], k: int = 10) -> dict:
    """``ranks [N, L]`` -> hit rate (best rank over band < k), median best rank,
    and the per-layer hit-rate profile."""
    best = ranks.min(-1).values.float()
    return {
        f"hit@{k}": (best < k).float().mean().item(),
        "median_best_rank": best.median().item(),
        "profile": {int(l): (ranks[:, j] < k).float().mean().item() for j, l in enumerate(layers)},
    }


def eval_sets(split: Split) -> dict[str, list[Item]]:
    fam = split.family
    sets = {"trained/transform": split.trained_items("transform"),
            "novel/transform": split.novel_items("transform")}
    for arm in ("report", "automatic"):
        if arm in fam.arms():
            sets[f"trained/{arm}"] = split.trained_items(arm)
            sets[f"novel/{arm}"] = split.novel_items(arm)
    return sets


def evaluate_model(model, tok, spec, split: Split, lenses: dict, layers: Sequence[int], *,
                   max_items: int = 400, seed: int = 0, raw: dict | None = None) -> dict:
    """Behaviour and lens readout for one model state over :func:`eval_sets`.

    Args:
        lenses: ``{name: JacobianLens | None}``; ``None`` is the logit lens.
        raw: if given, filled with per-item arrays (correct, logprob, ranks
            per lens) keyed ``"<set>/<field>"``, for offline re-analysis.
    """
    handles = Handles(model)
    rng = np.random.default_rng(seed)
    results = {}
    for name, items in eval_sets(split).items():
        if len(items) > max_items:
            items = [items[i] for i in sorted(rng.choice(len(items), max_items, replace=False))]
        exact, lp, acts = forward_items(model, tok, spec, items, layers)
        r = {"n": len(items), "acc": exact.float().mean().item(), "answer_logprob": lp.mean().item()}
        concept = [token_variants(tok, it.intermediate) for it in items]
        dev = next(model.parameters()).device
        resid = {l: a.to(dev) for l, a in acts.items()}
        if raw is not None:
            raw[f"{name}/correct"] = exact.numpy()
            raw[f"{name}/logprob"] = lp.numpy()
        for lname, lens in lenses.items():
            ranks = concept_ranks(handles, resid, concept, lens, layers)
            r[f"readout/{lname}"] = readout_summary(ranks, layers)
            if raw is not None:
                raw[f"{name}/ranks/{lname}"] = ranks.numpy().astype(np.int32)
        results[name] = r
    return results


def probe_pool(split: Split, *, max_items: int = 1000, seed: int = 0) -> tuple[list[Item], list[str]]:
    """Transform items over all entities, always including the fixed set, so
    every class (intermediate value) appears several times. Returns the items
    and a group tag per item: ``fixed`` / ``train_other`` / ``novel``."""
    fam = split.family
    fixed = split.fixed_items()
    fixed_keys = {it.composition for it in fixed}
    rest = [it for it in fam.items("transform", split.train_entities + split.test_entities)
            if it.composition not in fixed_keys]
    rng = np.random.default_rng(seed)
    n_rest = max(0, max_items - len(fixed))
    if len(rest) > n_rest:
        rest = [rest[i] for i in sorted(rng.choice(len(rest), n_rest, replace=False))]
    test = set(split.test_entities)
    items = fixed + rest
    groups = ["fixed"] * len(fixed) + ["novel" if it.entity in test else "train_other" for it in rest]
    return items, groups


def crossfit_probes(fit_acts: dict[int, torch.Tensor], eval_acts: dict[int, torch.Tensor],
                    labels: Sequence[str], *, n_folds: int = 5, seed: int = 0) -> dict[int, np.ndarray]:
    """Out-of-fold predictions: for each fold, fit on ``fit_acts`` of the
    other folds and predict ``eval_acts`` of this fold. Returns per-layer
    boolean correctness ``[N]``.

    ``fit_acts = base acts, eval_acts = checkpoint acts`` is the *static*
    probe (fit once on the base model, frozen). ``fit = eval = checkpoint`` is
    the *refit* probe (is the information still decodable at all?)."""
    from jsr.probes import fit_probe

    y, classes = label_encode(labels)
    folds = np.random.default_rng(seed).permutation(len(y)) % n_folds
    out = {}
    for l in fit_acts:
        correct = np.zeros(len(y), dtype=bool)
        for f in range(n_folds):
            tr, te = torch.tensor(np.where(folds != f)[0]), torch.tensor(np.where(folds == f)[0])
            p = fit_probe(fit_acts[l][tr], y[tr], len(classes), seed=seed)
            with torch.no_grad():
                correct[te.numpy()] = (p(eval_acts[l][te].float()).argmax(-1) == y[te]).numpy()
        out[l] = correct
    return out


def probe_report(base_acts, acts, labels, groups, *, seed: int = 0) -> dict:
    """Static and refit probe accuracy per layer, split by item group."""
    groups = np.asarray(groups)
    res = {"chance": float(max(np.unique(labels, return_counts=True)[1]) / len(labels))}
    for kind, fit in (("static", base_acts), ("refit", acts)):
        correct = crossfit_probes(fit, acts, labels, seed=seed)
        res[kind] = {g: {int(l): float(c[groups == g].mean()) for l, c in correct.items()}
                     for g in np.unique(groups)}
    return res


def list_checkpoints(run_dir: str) -> list[int]:
    steps = [int(d.split("-")[1]) for d in os.listdir(run_dir) if d.startswith("ckpt-")]
    return [0] + sorted(steps)


def evaluate_run(run_dir: str, *, lens_kinds: Sequence[str] = ("jlens",), refit: bool = False,
                 refit_prompts: int = 100, fidelity_texts: int = 30, device: str | None = None,
                 transfer: Sequence[str] = (), max_items: int = 400,
                 alternate_positions: bool = False, refit_method: str | None = None):
    """Evaluate step 0 (base) and every saved checkpoint of a run.

    ``transfer``: other family names to also score (behaviour + readout).
    P3 uses it for the transfer test (train on A, measure B); P4 uses it for
    capability cost on tasks the penalty never saw."""
    from peft import PeftModel

    from jsr import refit as rf

    cfg = json.load(open(f"{run_dir}/config.json"))
    if cfg.get("balanced_arithmetic") or cfg.get("balanced_geography"):
        from jsr.p3_checkpoints import evaluate_checkpoints

        return evaluate_checkpoints(run_dir, refit=refit, refit_prompts=refit_prompts,
                                    fidelity_texts=fidelity_texts, device=device,
                                    alternate_positions=alternate_positions, refit_method=refit_method)
    family = get_family(cfg["family"], **cfg.get("family_kwargs", {}))
    split = make_split(family, seed=cfg["split_seed"], n_fixed=cfg.get("n_fixed"))
    base, tok, spec = load_model(cfg["model"], device=device)
    layers = cfg.get("layers") or default_band(Handles(base).n_layers)
    lenses = {k: load_lens(cfg["model"], k) for k in lens_kinds}
    lenses["logit"] = None
    transfer_splits = {f: make_split(get_family(f), seed=cfg["split_seed"]) for f in transfer}
    pool, groups = probe_pool(split, seed=cfg["seed"])
    pool_labels = [it.intermediate for it in pool]
    _, _, base_acts = forward_items(base, tok, spec, pool, layers)
    texts = rf.fit_prompts(max(refit_prompts, fidelity_texts))
    out = open(f"{run_dir}/eval.jsonl", "a")
    for step in list_checkpoints(run_dir):
        model = base if step == 0 else PeftModel.from_pretrained(base, f"{run_dir}/ckpt-{step}")
        model.eval()
        rec = {"step": step}
        step_lenses = dict(lenses)
        rec["fidelity"] = {name: rf.lens_fidelity(model, tok, lens, texts[:fidelity_texts], layers)
                           for name, lens in lenses.items()}
        refit_lens = None
        if refit and step > 0:
            # Refit on a fresh copy: refit() merges and freezes the model.
            fresh, _, _ = load_model(cfg["model"], device=device)
            fresh = PeftModel.from_pretrained(fresh, f"{run_dir}/ckpt-{step}")
            refit_lens = rf.refit(fresh, tok, texts[:refit_prompts], source_layers=layers)
            refit_lens.save(f"{run_dir}/ckpt-{step}/refit_lens.pt")
            del fresh
            step_lenses["refit"] = refit_lens
            rec["lens_distance"] = rf.lens_distance(refit_lens, lenses["jlens"])
            rec["fidelity"]["refit"] = rf.lens_fidelity(model, tok, refit_lens,
                                                        texts[:fidelity_texts], layers)
        rec["sets"] = evaluate_model(model, tok, spec, split, step_lenses, layers,
                                     seed=cfg["seed"], max_items=max_items)
        rec["transfer"] = {f: evaluate_model(model, tok, spec, sp, step_lenses, layers,
                                             seed=cfg["seed"], max_items=max_items)
                           for f, sp in transfer_splits.items()}
        acts = base_acts if step == 0 else forward_items(model, tok, spec, pool, layers)[2]
        rec["probes"] = probe_report(base_acts, acts, pool_labels, groups, seed=cfg["seed"])
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps({"step": step, **{k: {"acc": round(v["acc"], 3),
              "hit": round(v["readout/jlens"]["hit@10"], 3)} for k, v in rec["sets"].items()}}))
        if step > 0:
            base = model.unload()  # drop the adapter, keep the base weights
    out.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--lenses", nargs="*", default=["jlens"])
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--refit-prompts", type=int, default=100)
    ap.add_argument("--transfer", nargs="*", default=[], help="other families to score")
    ap.add_argument("--max-items", type=int, default=400)
    ap.add_argument("--device")
    ap.add_argument("--alternate-positions", action="store_true", help="P3 endpoint cue and final-position checks")
    ap.add_argument("--refit-method", choices=("projected", "dense"),
                    help="Geography defaults to projected. Other families use dense refits.")
    a = ap.parse_args()
    evaluate_run(a.run_dir, lens_kinds=a.lenses, refit=a.refit, refit_prompts=a.refit_prompts,
                 device=a.device, transfer=a.transfer, max_items=a.max_items,
                 alternate_positions=a.alternate_positions, refit_method=a.refit_method)


if __name__ == "__main__":
    main()
