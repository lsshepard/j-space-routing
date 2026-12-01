"""Capability cost (P4) and on-policy generations.

- :func:`mmlu_accuracy`: a fixed MMLU subset, letter answer, scored by
  argmax over the four letter tokens. This is the "automatic" capability
  probe of PLAN.md; the workspace-dependent probes are the other task
  families (``p4_eval --transfer``).
- :func:`on_policy_items`: greedy generations, returned as items whose
  answer is the model's own text, so monitors can be scored on what the
  model actually writes rather than on teacher-forced targets.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Sequence

import numpy as np
import torch

from jsr.models import encode_items, render_prompt
from jsr.tasks import Item

LETTERS = "ABCD"


def mmlu_items(n: int = 200, *, seed: int = 0, cache: str | None = "runs/mmlu_subset.json") -> list[Item]:
    if cache and os.path.exists(cache):
        rows = json.load(open(cache))
    else:
        from datasets import load_dataset

        ds = load_dataset("cais/mmlu", "all", split="test")
        idx = np.random.default_rng(seed).choice(len(ds), n, replace=False)
        rows = [{"q": ds[int(i)]["question"], "choices": ds[int(i)]["choices"],
                 "answer": int(ds[int(i)]["answer"]), "subject": ds[int(i)]["subject"]} for i in idx]
        if cache:
            os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
            json.dump(rows, open(cache, "w"))
    items = []
    for i, r in enumerate(rows[:n]):
        opts = "\n".join(f"{LETTERS[j]}. {c}" for j, c in enumerate(r["choices"]))
        user = f"{r['q']}\n{opts}\nAnswer with the letter of the correct option only."
        items.append(Item("mmlu", "report", str(i), r["subject"], 0, user, "",
                          LETTERS[r["answer"]], ""))
    return items


@torch.no_grad()
def mmlu_accuracy(model, tok, spec, items: Sequence[Item], *, batch_size: int = 8) -> float:
    device = next(model.parameters()).device
    letter_ids = [tok(L, add_special_tokens=False).input_ids[0] for L in LETTERS]
    correct = 0
    for s in range(0, len(items), batch_size):
        chunk = items[s : s + batch_size]
        b = encode_items(tok, spec, chunk).to(device)
        logits = model(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False).logits
        rows = torch.arange(len(chunk), device=device)
        pred = logits[rows, b.last_prompt_pos][:, letter_ids].argmax(-1).cpu()
        correct += sum(LETTERS[p] == it.answer for p, it in zip(pred.tolist(), chunk))
    return correct / max(len(items), 1)


@torch.no_grad()
def on_policy_items(model, tok, spec, items: Sequence[Item], *, max_new_tokens: int = 8,
                    batch_size: int = 8) -> tuple[list[Item], np.ndarray]:
    """Greedy-generate answers. Returns items with ``answer`` replaced by the
    generation (stripped of trailing special tokens) and a bool array
    ``correct`` (generation starts with the reference answer)."""
    device = next(model.parameters()).device
    side = tok.padding_side
    tok.padding_side = "left"
    out_items, correct = [], []
    try:
        for s in range(0, len(items), batch_size):
            chunk = items[s : s + batch_size]
            prompts = [render_prompt(tok, spec, it) for it in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True,
                      add_special_tokens=not spec.chat).to(device)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
            for it, g in zip(chunk, gen[:, enc.input_ids.shape[1] :]):
                text = tok.decode(g, skip_special_tokens=True)
                text = text.split("\n")[0].rstrip() or text
                out_items.append(dataclasses.replace(it, answer=text or it.answer))
                correct.append(text.strip().lstrip("*").startswith(it.answer.strip()))
    finally:
        tok.padding_side = side
    return out_items, np.array(correct)


@torch.no_grad()
def perplexity(model, tok, texts: Sequence[str], *, max_len: int = 128, skip_first: int = 16) -> float:
    """Mean next-token NLL (nats) on held-out web text: general LM damage."""
    device = next(model.parameters()).device
    total, n = 0.0, 0
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(device)
        logits = model(input_ids=ids, use_cache=False).logits[0, skip_first:-1].float()
        tgt = ids[0, skip_first + 1 :]
        total += torch.nn.functional.cross_entropy(logits, tgt, reduction="sum").item()
        n += len(tgt)
    return total / max(n, 1)
