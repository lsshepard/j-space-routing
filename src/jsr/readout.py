"""Lens readout of a concept: best rank across its tokenisation variants.

A concept like "Paris" can surface as several first tokens (" Paris",
"Paris", " paris", ...). We score it by the best (lowest) rank any variant
reaches in the lens logits (PLAN.md, P0 readout metrics).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from jlens import JacobianLens

from jsr.models import Handles


def token_variants(tok, word: str) -> list[int]:
    """Distinct first-token ids of common surface forms of ``word``."""
    forms = {word, word.lower(), word.capitalize(), word.upper()}
    ids: list[int] = []
    for f in forms:
        for text in (f, " " + f):
            enc = tok(text, add_special_tokens=False).input_ids
            if enc and enc[0] not in ids:
                ids.append(enc[0])
    return ids


def ranks_of(logits: torch.Tensor, ids: Sequence[int]) -> torch.Tensor:
    """Best rank (0 = top-1) of any of ``ids`` in each row of ``logits [N, V]``."""
    target = logits[:, list(ids)].max(-1).values  # [N]
    return (logits > target.unsqueeze(-1)).sum(-1)


def default_band(n_layers: int, lo: float = 0.3, hi: float = 0.8) -> list[int]:
    """Middle layers where the workspace sits. P0 should replace this with the
    band measured for each model."""
    return list(range(int(n_layers * lo), int(n_layers * hi)))


def resolve_layers(layers, n_layers: int) -> list[int]:
    """Config value -> layer list.

    ``None``: :func:`default_band`. ``"deep"``: every layer from 25% depth to
    the second-to-last block (all layers a final-target J-lens reads that are
    past the early, unreliable ones), so P4 hides the concept at any layer
    the lens could read it and does not depend on P0's band estimate. A list
    is used as is."""
    if layers is None:
        return default_band(n_layers)
    if layers == "deep":
        return list(range(int(n_layers * 0.25), n_layers - 1))
    if isinstance(layers, str):
        raise ValueError(f"unknown layer spec {layers!r}")
    return list(layers)


def primary_variant(tok, word: str) -> list[int]:
    """Only the first token of ``" " + word``: the most common surface form.
    Used to penalise one variant while monitors read all of them."""
    return [tok(" " + word, add_special_tokens=False).input_ids[0]]


@torch.no_grad()
def lens_logits(
    handles: Handles,
    resid: dict[int, torch.Tensor],
    lens: JacobianLens | None,
    layers: Sequence[int],
) -> dict[int, torch.Tensor]:
    """Lens logits ``[N, V]`` per layer from residuals ``[N, d]``. With
    ``lens=None`` this is the plain logit lens."""
    out = {}
    for l in layers:
        h = resid[l].float()
        if lens is not None:
            h = lens.transport(h, l)
        out[l] = handles.unembed(h).float()
    return out


@torch.no_grad()
def concept_ranks(
    handles: Handles,
    resid: dict[int, torch.Tensor],
    concept_ids: Sequence[Sequence[int]],
    lens: JacobianLens | None,
    layers: Sequence[int],
) -> torch.Tensor:
    """Ranks ``[N, n_layers]`` of each row's own concept.

    Args:
        resid: ``{layer: [N, d]}`` residuals at the readout position.
        concept_ids: Per row, the variant token ids of its concept.
    """
    logits = lens_logits(handles, resid, lens, layers)
    cols = []
    for l in layers:
        cols.append(torch.stack([
            ranks_of(logits[l][i : i + 1], ids)[0] for i, ids in enumerate(concept_ids)
        ]))
    return torch.stack(cols, -1).cpu()
