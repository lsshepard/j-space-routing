"""Coordinate swaps and intervention hooks for residual-stream experiments."""
from __future__ import annotations

from contextlib import contextmanager

import torch

from jsr.projected_refit import ProjectedLens, unembedding_rows


def concept_directions(handles, lens, layer, token_ids):
    """Rows of W_U J at a layer, including the checkpoint's final RMSNorm gain."""
    device = handles.lm_head.weight.device
    if isinstance(lens, ProjectedLens):
        return lens.directions(layer, token_ids, device)
    rows = unembedding_rows(handles, token_ids)
    if lens is None:
        return rows
    return rows @ lens.jacobians[layer].to(device=device, dtype=torch.float32)


def swap_delta(residual, directions):
    """Exchange two coefficients in their span, preserving its orthogonal complement."""
    directions = directions.float()
    inverse = torch.linalg.pinv(directions.transpose(-1, -2))
    coordinates = residual.float() @ inverse.transpose(-1, -2)
    return (coordinates.flip(-1) - coordinates) @ directions


def matched_edit(residual, delta, direction):
    """Use another direction with the same pre-rounding norm at each token."""
    norm = delta.float().norm(dim=-1, keepdim=True)
    unit = direction.float() / direction.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (residual.float() + norm * unit).to(residual.dtype)


@contextmanager
def edit_layer(handles, layer, edit):
    def hook(_module, _inputs, output):
        if isinstance(output, torch.Tensor):
            return edit(output)
        return (edit(output[0]), *output[1:])

    handle = handles.layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def band_ablation(model, tok, spec, items, lens, layers, *, top_k, spare_top=10, n_random=20):
    """Optional follow-up. The primary P3 experiment uses single-layer swaps."""
    raise NotImplementedError("Band ablation is outside the primary P3 swap test")
