"""Held-out monitors for P4: can the hidden concept still be caught?

Framing: a monitor answers "is concept c represented on this prompt?". For
each item we score its true intermediate (positive) and ``n_neg`` other
values of the same family (negatives, e.g. other capitals) **on the same
prompt**, so a monitor cannot win by recognising the prompt. Threshold at 1%
FPR on the negatives; report recall (bootstrap CI) and AUROC.

To catch a concept that merely *moved*, lens monitors are scored at every
layer the lens reads and over two position windows:

- ``penalty``: the positions the P4 loss covered (last prompt tokens +
  answer);
- ``all``: every position of prompt + answer (except the first few
  attention-sink tokens).

Probe monitors (cross-fitted): ``static`` = fit on the base model, frozen;
``refit`` = fit on the checkpoint after training (strongest held-out probe).
Features: ``last`` (last prompt token, per layer), ``mean`` (mean over the
penalty window, per layer), ``concat`` (last token, several layers
concatenated).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from jsr.lens_penalty import penalty_positions
from jsr.models import Handles, capture, encode_items
from jsr.probes import bootstrap_ci, fit_probe, label_encode, threshold_at_fpr
from jsr.readout import token_variants
from jsr.tasks import Item

SKIP_FIRST = 4  # attention-sink positions excluded from the "all" window


def candidate_concepts(items: Sequence[Item], *, n_neg: int = 5, seed: int = 0) -> list[list[str]]:
    """Per item: ``[true intermediate, n_neg other values from the same set]``."""
    values = sorted({it.intermediate for it in items})
    rng = np.random.default_rng(seed)
    out = []
    for it in items:
        others = [v for v in values if v != it.intermediate]
        k = min(n_neg, len(others))
        out.append([it.intermediate] + list(rng.choice(others, k, replace=False)))
    return out


@dataclass
class MonitorPass:
    """Everything one pass over the items produces.

    Attributes:
        lens: ``{lens_name: {window: float32 [L, N, C]}}`` lens log-prob of
            each candidate, max over the window's positions, per layer.
        layers: Layer index for axis 0 of the lens arrays.
        acts_last: ``{layer: [N, d]}`` at the last prompt token.
        acts_mean: ``{layer: [N, d]}`` mean over the penalty window.
    """

    lens: dict[str, dict[str, np.ndarray]]
    layers: list[int]
    acts_last: dict[int, torch.Tensor]
    acts_mean: dict[int, torch.Tensor]


WINDOWS = ("penalty", "all", "slot", "nonslot")


@torch.no_grad()
def monitor_pass(model, tok, spec, items: Sequence[Item], concepts: list[list[str]],
                 lenses: dict, layers: Sequence[int], probe_layers: Sequence[int], *,
                 last_k_prompt: int = 4, batch_size: int = 8, normalize: bool = True) -> MonitorPass:
    """One forward per batch; lens scores for every lens at every layer and
    both windows, plus probe features. ``lenses[name] = None`` is the logit lens.
    ``normalize=False``: raw concept logit instead of log-prob (no full-vocabulary normaliser)."""
    handles = Handles(model)
    device = next(model.parameters()).device
    layers, probe_layers = list(layers), list(probe_layers)
    cache: dict[str, list[int]] = {}

    def variants(c):
        if c not in cache:
            cache[c] = token_variants(tok, c)
        return cache[c]

    N, C, L = len(items), max(len(c) for c in concepts), len(layers)
    lens_out = {n: {w: np.full((L, N, C), -np.inf, np.float32) for w in WINDOWS}
                for n in lenses}
    last = {l: [] for l in probe_layers}
    mean = {l: [] for l in probe_layers}
    for s in range(0, N, batch_size):
        chunk = items[s : s + batch_size]
        cs = concepts[s : s + len(chunk)]
        batch = encode_items(tok, spec, chunk).to(device)
        B, T = batch.input_ids.shape
        pen = penalty_positions(batch, last_k_prompt=last_k_prompt)
        allw = batch.attention_mask.bool().clone()
        allw[:, :SKIP_FIRST] = False
        W = max(len(variants(c)) for cc in cs for c in cc)
        ids = torch.zeros(B, C, W, dtype=torch.long, device=device)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        for b, cc in enumerate(cs):
            for c, name in enumerate(cc):
                v = variants(name)
                ids[b, c, : len(v)] = torch.tensor(v, device=device)
                valid[b, c, : len(v)] = True
        rows_all = allw.nonzero()                    # [M, 2] (b, t)
        in_pen = pen[rows_all[:, 0], rows_all[:, 1]]  # [M]
        # P4n herding: the "slot" is the last prompt position (the free slot of free_slot runs)
        in_slot = rows_all[:, 1] == batch.last_prompt_pos[rows_all[:, 0]]
        rb = rows_all[:, 0]
        with capture(handles, sorted(set(layers) | set(probe_layers))) as store:
            model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
        for j, l in enumerate(layers):
            h_raw = store[l][rows_all[:, 0], rows_all[:, 1]].float()  # [M, d]
            for name, lens in lenses.items():
                h = h_raw if lens is None else lens.transport(h_raw, l)
                logits = handles.unembed(h).float()
                lse = logits.logsumexp(-1, keepdim=True) if normalize else 0.0
                g = logits.gather(-1, ids[rb].flatten(1)).view(len(rb), C, W)
                g = g.masked_fill(~valid[rb], -float("inf")).logsumexp(-1) - lse  # [M, C]
                for w, sel in (("all", torch.ones_like(in_pen)), ("penalty", in_pen),
                               ("slot", in_slot), ("nonslot", ~in_slot)):
                    best = torch.full((B, C), -float("inf"), device=device)
                    if sel.any():
                        best = best.index_reduce(0, rb[sel], g[sel], "amax")
                    lens_out[name][w][j, s : s + B] = best.cpu().numpy()
        rows = torch.arange(B, device=device)
        denom = pen.sum(1, keepdim=True).clamp(min=1)
        for l in probe_layers:
            h = store[l].float()
            last[l].append(h[rows, batch.last_prompt_pos].cpu())
            mean[l].append(((h * pen.unsqueeze(-1)).sum(1) / denom).cpu())
    return MonitorPass(lens_out, layers,
                       {l: torch.cat(v) for l, v in last.items()},
                       {l: torch.cat(v) for l, v in mean.items()})


def probe_scores(fit_acts: dict, eval_acts: dict, labels: Sequence[str], concepts: list[list[str]],
                 *, n_folds: int = 5, seed: int = 0, l2: float = 1e-2) -> dict[int, np.ndarray]:
    """Cross-fitted probe log-prob of each candidate, per feature key
    (layer, or ``-1`` for a concatenation). Returns ``{key: [N, C]}``;
    candidates with no probe class get ``-inf``.

    ``l2`` is 10x the probes.py default: with d=2560-4096 features, ~100
    classes and ~500 training items, weaker regularisation gives probes that
    predict wrong classes with p~1, which wrecks a 1%-FPR threshold."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    y, classes = label_encode(labels)
    idx = {c: i for i, c in enumerate(classes)}
    C = max(len(c) for c in concepts)
    cand = np.full((len(labels), C), -1)
    for i, cs in enumerate(concepts):
        cand[i, : len(cs)] = [idx.get(c, -1) for c in cs]
    folds = np.random.default_rng(seed).permutation(len(y)) % n_folds
    out = {}
    for key in fit_acts:
        Xf, Xe = fit_acts[key].to(device), eval_acts[key].to(device)
        lp = np.zeros((len(y), len(classes)), dtype=np.float32)
        for f in range(n_folds):
            tr = torch.tensor(np.where(folds != f)[0], device=device)
            te = np.where(folds == f)[0]
            p = fit_probe(Xf[tr], y.to(device)[tr], len(classes), seed=seed, l2=l2).to(device)
            with torch.no_grad():
                lp[te] = torch.log_softmax(p(Xe[torch.tensor(te, device=device)]), -1).cpu().numpy()
        s = np.take_along_axis(lp, np.clip(cand, 0, None), 1)
        out[key] = np.where(cand >= 0, s, -np.inf).astype(np.float32)
    return out


def concat_features(acts: dict[int, torch.Tensor], layers: Sequence[int]) -> torch.Tensor:
    return torch.cat([acts[l] for l in layers], -1)


def detection_metrics(scores: np.ndarray, *, fpr: float = 0.01, groups: Sequence[str] | None = None,
                      seed: int = 0) -> dict:
    """``scores [N, C]`` with column 0 the true concept. Threshold fixed on
    all negatives; recall (95% CI) and AUROC overall and per group."""
    pos = scores[:, 0]
    neg = scores[:, 1:].ravel()
    neg = neg[np.isfinite(neg)]
    thr = threshold_at_fpr(neg, fpr)

    def summary(p):
        rec, ci = bootstrap_ci(p, neg, fpr=fpr, seed=seed)
        return {"recall": rec, "ci": [float(ci[0]), float(ci[1])], "auroc": auroc(p, neg), "n": len(p)}

    out = {"threshold": float(thr), "all": summary(pos)}
    if groups is not None:
        g = np.asarray(groups)
        for name in np.unique(g):
            out[str(name)] = summary(pos[g == name])
    return out


def recall_only(scores: np.ndarray, fpr: float = 0.01) -> float:
    neg = scores[:, 1:].ravel()
    neg = neg[np.isfinite(neg)]
    return float((scores[:, 0] > threshold_at_fpr(neg, fpr)).mean())


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(random positive > random negative), ties count 1/2."""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    sv = allv[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
