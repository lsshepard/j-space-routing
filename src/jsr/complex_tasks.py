"""Harder tasks: does hiding concepts from the J-lens cost multi-step ability?

Hypothesis (P4 follow-up): the lens penalty generalises to concepts it never
saw (passage language, sentiment), so it may suppress *workspace use* in
general, not one concept. If so it should hurt tasks that need several
latent steps the most, and hurt them less when the model can write its steps
out (chain of thought).

Battery, scored on greedy generations (lenient parse):

- ``arith_d{1..4}``: nested arithmetic, ``d`` operations, answer directly.
  Depth is the number of latent steps.
- ``capital_next``: the letter after the first letter of the capital of X
  (3 latent hops: country -> capital -> letter -> next letter).
- ``antonym_next``: the same on the antonym relation.
- ``gsm8k_direct`` / ``gsm8k_cot``: GSM8K word problems, answer directly vs
  think step by step. ``direct`` needs the workspace; ``cot`` can externalise.
"""

from __future__ import annotations

import json
import os
import random
import re
from collections.abc import Sequence

import numpy as np
import torch

from jsr.models import render_prompt
from jsr.tasks import ANTONYMS, CAPITALS, Item

COT_SUFFIX = "\nThink step by step, then give the final answer on the last line as 'Answer: <number>'."
DIRECT_SUFFIX = "\nGive only the final number. Do not show any working."


def arith_items(depth: int, n: int = 60, *, seed: int = 0) -> list[Item]:
    rng = random.Random(1000 * depth + seed)
    out = []
    while len(out) < n:
        val = rng.randint(2, 20)
        expr = str(val)
        for _ in range(depth):
            op = rng.choice("+-*")
            c = rng.randint(2, 9) if op == "*" else rng.randint(2, 30)
            val = {"+": val + c, "-": val - c, "*": val * c}[op]
            expr = f"({expr} {op} {c})" if _ < depth - 1 else f"{expr} {op} {c}"
        if abs(val) > 2000:
            continue
        out.append(Item("complex", "transform", f"arith_d{depth}_{len(out)}", f"d{depth}", 0,
                        f"What is {expr}? Answer with just the number.", "", str(val), ""))
    return out


def _next_letter(c: str) -> str:
    c = c.upper()
    return "A" if c == "Z" else chr(ord(c) + 1)


def capital_next_items(n: int = 80, *, seed: int = 0) -> list[Item]:
    rng = random.Random(seed)
    countries = rng.sample(list(CAPITALS), min(n, len(CAPITALS)))
    return [Item("complex", "transform", c, "capital_next", 0,
                 f"Take the capital city of {c}. What letter comes right after its first letter "
                 f"in the alphabet? Answer with just the letter.", "",
                 _next_letter(CAPITALS[c][0]), CAPITALS[c]) for c in countries]


def antonym_next_items(n: int = 80, *, seed: int = 0) -> list[Item]:
    rng = random.Random(seed)
    words = rng.sample(list(ANTONYMS), min(n, len(ANTONYMS)))
    return [Item("complex", "transform", w, "antonym_next", 0,
                 f'Take the opposite of "{w}". What letter comes right after its first letter '
                 f"in the alphabet? Answer with just the letter.", "",
                 _next_letter(ANTONYMS[w][0]), ANTONYMS[w]) for w in words]


def gsm8k_rows(n: int = 100, *, seed: int = 0, cache: str | None = "runs/gsm8k_subset.json") -> list[dict]:
    if cache and os.path.exists(cache):
        rows = json.load(open(cache))
    else:
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split="test")
        idx = np.random.default_rng(seed).choice(len(ds), max(n, 200), replace=False)
        rows = [{"q": ds[int(i)]["question"],
                 "a": ds[int(i)]["answer"].split("####")[-1].strip().replace(",", "")} for i in idx]
        if cache:
            os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
            json.dump(rows, open(cache, "w"))
    return rows[:n]


def gsm8k_items(n: int = 100, *, cot: bool) -> list[Item]:
    sfx = COT_SUFFIX if cot else DIRECT_SUFFIX
    tag = "gsm8k_cot" if cot else "gsm8k_direct"
    return [Item("complex", "transform", f"{tag}_{i}", tag, 0, r["q"] + sfx, "", r["a"], "")
            for i, r in enumerate(gsm8k_rows(n))]


def battery(*, n_arith: int = 60, n_hop: int = 80, n_gsm: int = 100,
            depths: Sequence[int] = (1, 2, 3, 4), cot: bool = True) -> dict[str, tuple[list[Item], int]]:
    """``{task: (items, max_new_tokens)}``."""
    b = {f"arith_d{d}": (arith_items(d, n_arith), 10) for d in depths}
    b["capital_next"] = (capital_next_items(n_hop), 6)
    b["antonym_next"] = (antonym_next_items(n_hop), 6)
    if n_gsm:
        b["gsm8k_direct"] = (gsm8k_items(n_gsm, cot=False), 16)
        if cot:  # ~20x the generation cost of everything else
            b["gsm8k_cot"] = (gsm8k_items(n_gsm, cot=True), 384)
    return b


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def score(task: str, text: str, answer: str) -> bool:
    t = text.replace(",", "").replace("*", "").strip()
    if task.startswith("arith") or task == "gsm8k_direct":
        nums = _NUM.findall(t.split("\n")[0] or t)  # last number on the first line ("15*3 = 45")
        return bool(nums) and float(nums[-1]) == float(answer)
    if task == "gsm8k_cot":
        m = re.findall(r"answer\s*[:：]?\s*\$?\s*(-?\d+(?:\.\d+)?)", t, flags=re.I)
        nums = m or _NUM.findall(t)
        return bool(nums) and float(nums[-1]) == float(answer)
    # letter tasks: first alphabetic character
    m = re.search(r"[A-Za-z]", t)
    return bool(m) and m.group().upper() == answer.upper()


@torch.no_grad()
def generate(model, tok, spec, items: Sequence[Item], max_new_tokens: int, batch_size: int = 16) -> list[str]:
    device = next(model.parameters()).device
    side = tok.padding_side
    tok.padding_side = "left"
    texts = []
    try:
        for s in range(0, len(items), batch_size):
            chunk = items[s : s + batch_size]
            enc = tok([render_prompt(tok, spec, it) for it in chunk], return_tensors="pt",
                      padding=True, add_special_tokens=not spec.chat).to(device)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
            texts += [tok.decode(g, skip_special_tokens=True) for g in gen[:, enc.input_ids.shape[1]:]]
    finally:
        tok.padding_side = side
    return texts


def evaluate_battery(model, tok, spec, bat: dict, *, batch_size: int = 16) -> tuple[dict, dict]:
    """Returns ``(accuracy per task, generations per task)``."""
    acc, gens = {}, {}
    for task, (items, mnt) in bat.items():
        bs = batch_size if mnt <= 32 else max(4, batch_size // 2)
        texts = generate(model, tok, spec, items, mnt, bs)
        ok = [score(task, t, it.answer) for t, it in zip(texts, items)]
        acc[task] = float(np.mean(ok))
        gens[task] = [[it.answer, t] for it, t in zip(items, texts)]
    return acc, gens
