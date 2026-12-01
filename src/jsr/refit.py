"""Refit the J-lens on a fine-tuned checkpoint and check lens validity.

P3 must tell "the intermediate left the J-space" apart from "the base lens is
stale". So at each checkpoint we:

1. refit J on the merged model with a fixed prompt set (same prompts for
   every checkpoint and seed, so differences are the model's, not the data's);
2. compare refit vs base lens (:func:`lens_distance`);
3. measure each lens's fidelity on unrelated text (:func:`lens_fidelity`):
   does the lens at layer l predict the model's own final top-1 token?

The paper fits on 1000 x 128-token prompts; ~100 is usable (jlens README).
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence

import jlens
import torch
from jlens import JacobianLens

from jsr.models import Handles, capture, unwrap


def fit_prompts(n: int = 100, *, seed: int = 0, cache: str | None = "runs/fit_prompts.json",
                min_chars: int = 600) -> list[str]:
    """``n`` wikitext-103 paragraphs (the corpus the pre-fitted lenses used)."""
    if cache and os.path.exists(cache):
        texts = json.load(open(cache))
        if len(texts) >= n:
            return texts[:n]
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    texts = []
    for row in ds:
        t = row["text"].strip()
        if len(t) >= min_chars and not t.startswith("="):
            texts.append(t[:2000])
            if len(texts) >= n:
                break
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        json.dump(texts, open(cache, "w"))
    return texts


def refit(model, tok, prompts: Sequence[str], *, source_layers: Sequence[int] | None = None,
          dim_batch: int = 32, max_seq_len: int = 128, checkpoint_path: str | None = None
          ) -> JacobianLens:
    """Fit a J-lens on ``model`` (a peft model is merged first).

    Destructive: merges the adapter and freezes all parameters (jlens.from_hf
    does this). Call it last on a model you will discard."""
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    lm = jlens.from_hf(unwrap(model), tok)
    return jlens.fit(lm, prompts=list(prompts), source_layers=source_layers,
                     dim_batch=dim_batch, max_seq_len=max_seq_len,
                     checkpoint_path=checkpoint_path)


def lens_distance(a: JacobianLens, b: JacobianLens) -> dict[int, float]:
    """Relative Frobenius distance ``|J_a - J_b| / |J_b|`` per shared layer.
    Compare against the distance between two independent fits of the *base*
    model (fit noise floor) before calling a change real."""
    return {l: ((a.jacobians[l] - b.jacobians[l]).norm() / b.jacobians[l].norm()).item()
            for l in sorted(set(a.source_layers) & set(b.source_layers))}


@torch.no_grad()
def lens_fidelity(model, tok, lens: JacobianLens | None, texts: Sequence[str],
                  layers: Sequence[int], *, k: int = 10, max_len: int = 128,
                  skip_first: int = 16) -> dict[int, float]:
    """Fraction of positions where the model's own next-token top-1 is in the
    lens top-``k`` at layer ``l`` (``lens=None``: logit lens). A lens that has
    gone stale on the fine-tuned model drops here on text unrelated to training."""
    handles = Handles(model)
    device = next(model.parameters()).device
    final = handles.n_layers - 1
    hits = {l: 0 for l in layers}
    total = 0
    for text in texts:
        ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(device)
        with capture(handles, list(layers) + [final]) as store:
            model(input_ids=ids, use_cache=False)
        top1 = handles.unembed(store[final][0, skip_first:]).argmax(-1)
        total += len(top1)
        for l in layers:
            h = store[l][0, skip_first:].float()
            if lens is not None:
                h = lens.transport(h, l)
            topk = handles.unembed(h).topk(k, -1).indices
            hits[l] += (topk == top1.unsqueeze(-1)).any(-1).sum().item()
    return {l: hits[l] / max(total, 1) for l in layers}
