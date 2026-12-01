"""Causal tools: intermediate swap, J-coordinate clamp, band ablation.

Owned by P0 (PLAN.md). Not implemented yet; this file fixes the interface
that ``evaluate.py`` will call once they exist, so P3/P4 can plug them in.

J-lens vectors are rows of ``W_U J_l``: for token ``t`` at layer ``l``,
``v_l(t) = J_l^T W_U[t]`` (ignoring the final norm's diagonal gain, which
should be folded into ``W_U``).
"""

from __future__ import annotations

from collections.abc import Sequence


def swap_effect(model, tok, spec, items, src: Sequence[str], dst: Sequence[str],
                lens, layers: Sequence[int]):
    """Two-vector pseudoinverse swap of ``src -> dst`` intermediate at the band
    layers; return the logit difference ``logit(answer_dst) - logit(answer_src)``
    before vs after, per item."""
    raise NotImplementedError("P0: intermediate swap")


def band_ablation(model, tok, spec, items, lens, layers: Sequence[int], *, top_k: int,
                  spare_top: int = 10, n_random: int = 20):
    """Project out the top-k J-directions across the band (sparing the clean
    top-10 tokens); compare the answer log-prob drop against random directions
    of matched norm, number and band."""
    raise NotImplementedError("P0: band ablation")
