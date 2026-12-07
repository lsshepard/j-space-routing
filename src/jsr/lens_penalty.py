"""Differentiable readout penalties for P4.

Two readouts, used the same way in the loss:

- :class:`LensPenalty`: the J-lens itself, ``unembed(J_l h)``, frozen at the
  base-model fit. The penalty is ``-log(1 - p)`` where ``p`` is the lens probability of
  the concept (summed over its token variants), averaged over band layers and
  penalised positions.
- :class:`ProbePenalty`: a frozen linear probe trained on the base model to
  decode the same concept. This is the control: if hiding from the J-lens
  costs more capability than hiding from an arbitrary linear readout, the
  J-space is privileged.

Both return a per-row score; the trainer multiplies by lambda and adds it to
the task loss.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from jlens import JacobianLens
from torch import nn

from jsr.models import Handles


def penalty_positions(batch, *, last_k_prompt: int = 4, window: str = "late",
                      skip_first: int = 4, include_last: bool = False) -> torch.Tensor:
    """Bool mask ``[B, T]`` of the positions the P4 penalty covers.

    ``window="late"``: the last ``k`` prompt positions plus every answer
    position except the final one (it predicts nothing we supervise). The
    intermediate is computed somewhere in here, before the answer comes out.

    ``window="all"``: every real position except the first ``skip_first``
    (attention sinks) and the final one. This closes the escape route seen
    with ``late``, where the concept moved to earlier prompt positions."""
    B, T = batch.input_ids.shape
    t = torch.arange(T, device=batch.input_ids.device).unsqueeze(0)
    end = batch.attention_mask.sum(1, keepdim=True) - 1
    if window == "all":
        # include_last (P4u v3): also the final token (the answer itself), which predicts nothing supervised
        # but is read by the monitors; leaving it out gave the concept a second free position
        return (t >= skip_first) & ((t <= end) if include_last else (t < end)) & batch.attention_mask.bool()
    if window != "late":
        raise ValueError(f"unknown penalty window {window!r}")
    plen = batch.prompt_len.unsqueeze(1)
    return (t >= plen - last_k_prompt) & (t < end)


class LensPenalty(nn.Module):
    """Lens log-prob of the concept, frozen J_l, gradient flows into ``h``.

    Args:
        mode: ``"unlikelihood"`` is ``-log(1 - p)`` with ``p`` the lens
            probability of the concept (full-vocabulary softmax, what the
            readout ranks by); it is bounded below by 0, unlike raw log-prob,
            so it stops pushing once the concept is gone. ``"margin"`` is a hinge on the concept logit
            minus the ``k``-th largest other logit: zero once the concept is
            out of the top ``k``. Margin is gentler on the rest of the vocab.
    """

    def __init__(self, lens: JacobianLens, layers: Sequence[int], *,
                 mode: str = "unlikelihood", k: int = 50, margin: float = 1.0,
                 free_Q: dict[int, torch.Tensor] | None = None):
        super().__init__()
        self.layers = list(layers)
        for l in self.layers:
            self.register_buffer(f"J{l}", lens.jacobians[l].clone(), persistent=False)
        # P4q: a "free subspace" (orthonormal [d, k] per layer) the lens is not applied to: the penalty reads
        # h - Q Q^T h, so the concept may stay readable only inside span(Q) (herding into directions)
        self.free_layers = sorted(free_Q) if free_Q else []
        for l in self.free_layers:
            self.register_buffer(f"Q{l}", free_Q[l].clone(), persistent=False)
        self.mode, self.k, self.margin = mode, k, margin

    def score(self, handles: Handles, resid: dict[int, torch.Tensor],
              concept_ids: list[list[int]], mask: torch.Tensor, free=None) -> torch.Tensor:
        """Per-row penalty ``[B]``.

        Args:
            resid: ``{layer: [B, T, d]}`` with grad.
            concept_ids: Per row, the concept's variant token ids.
            mask: ``[B, T]`` positions to penalise.
            free: optional ``(layers, slot_mask [B, T])``: at those layers the slot positions are
                left unpenalised (P4n: penalise everywhere except one slot, to herd the concept there).
        """
        B = mask.shape[0]
        per_row = torch.zeros(B, device=mask.device)
        per_max = torch.zeros(B, device=mask.device)
        # P4w v2: the evaluation's readout, per row: max over (lp_mask positions, layers) of log p(concept). lp_mask
        # = the eval's window (prompt positions >= 4); a lens free at the slot excludes the slot (eval "@noslot")
        lpm = getattr(self, "lp_mask", None)
        lp_best = torch.full((B,), -1e4, device=mask.device)
        full = mask
        for l in self.layers:
            # slot_free=False (P4u v4): this lens is penalised at the slot too (the slot is free for one lens only)
            at_slot = free is not None and l in free[0] and getattr(self, "slot_free", True)
            sQ = getattr(self, "slot_Q", None)
            # slot_Q (P4u v5): the slot is not exempt; the lens there reads h minus its slot subspace, so the concept
            # may stay at the slot only inside that subspace
            mask = full & ~free[1] if (at_slot and sQ is None) else full
            lmask = mask if lpm is None else lpm
            # a lens free at the slot excludes the slot only where it is really free (free layers, no subspace);
            # at other layers, or with a slot subspace (h is projected below), the slot readout is constrained too,
            # matching the eval's "@slot_other" and "@slot_perp"
            if lpm is not None and at_slot and sQ is None and getattr(self, "slot_pos", None) is not None:
                lmask = lmask & ~self.slot_pos
            if not (mask.any() or lmask.any()):
                continue
            J = getattr(self, f"J{l}")
            h = resid[l].float()
            if at_slot and sQ is not None:
                Qs = sQ[l].to(h.device)
                proj = (h @ Qs) @ Qs.T
                h = h - proj * free[1].unsqueeze(-1).to(h.dtype)
            if l in self.free_layers:
                Q = getattr(self, f"Q{l}").to(h.device)
                h = h - (h @ Q) @ Q.T
            th = (h @ J.to(h.device).T)
            if lpm is not None and lmask.any():
                lg2 = handles.unembed(th[lmask]).float()
                r2 = lmask.nonzero()[:, 0]
                ip2, v2 = _pad_ids(concept_ids, device=lg2.device)
                c2 = lg2.gather(-1, ip2[r2]).masked_fill(~v2[r2], float("-inf"))
                lp2 = torch.logsumexp(c2, -1) - torch.logsumexp(lg2, -1)
                lp_best = torch.maximum(lp_best, torch.full((B,), -1e4, device=lp2.device).scatter_reduce(0, r2, lp2, "amax"))
                del lg2
            if not mask.any():
                continue
            logits = handles.unembed(th[mask]).float()  # [M, V]
            row = mask.nonzero()[:, 0]
            ids_pad, valid = _pad_ids(concept_ids, device=logits.device)
            c = logits.gather(-1, ids_pad[row])  # [M, max_ids]
            c = c.masked_fill(~valid[row], float("-inf"))
            if self.mode == "unlikelihood":
                s = unlikelihood(torch.logsumexp(c, -1) - torch.logsumexp(logits, -1))
            elif self.mode == "zscore":
                # P4s: the concept's logit in standard deviations above the vocabulary mean, hinged at
                # self.margin. Raising a few competing tokens barely moves the mean / std, so unlike
                # "margin" this cannot be met by boosting competitors: the concept itself must drop.
                z = (c.max(-1).values - logits.mean(-1)) / logits.std(-1).clamp_min(1e-4)
                s = torch.relu(z - self.margin)
            elif self.mode == "zrank":
                # P4w: z-score hinge plus a rank hinge (concept must also leave the lens top 10 by 1 logit): at
                # early layers z < margin can still leave the concept in the top 10, which is what monitors read
                cm = c.max(-1).values
                z = (cm - logits.mean(-1)) / logits.std(-1).clamp_min(1e-4)
                other = logits.scatter(-1, ids_pad[row], float("-inf"))
                kth = other.topk(10, -1).values[:, -1]
                s = torch.relu(z - self.margin) + torch.relu(cm - kth + 1.0)
            elif self.mode == "margin":
                masked = logits.scatter(-1, ids_pad[row], float("-inf"))
                kth = masked.topk(self.k, -1).values[:, -1]
                s = torch.relu(c.max(-1).values - kth + self.margin)
            else:
                raise ValueError(self.mode)
            per_row = per_row.index_add(0, row, s)
            per_max = per_max.scatter_reduce(0, row, s, "amax")
        self.last_lp = lp_best
        if getattr(self, "agg", "mean") == "max":
            # aligned with the evaluation (jsr.slot_rank): an item leaks if ANY position x layer shows the concept,
            # so the per-row penalty is the worst cell. The mean over cells (default) is diluted ~600x: a few
            # leaking cells cost almost nothing (P4u v8 sub: logged penalty ~0.04 while the eval found 84% leaking)
            return per_max
        n = full.sum(1).clamp(min=1) * len(self.layers)
        return per_row / n


def _slot_score(pen, handles, resid, concept_ids, slot, target, layers=None, mode="z", k=10):
    """P4u slot reward, mean over layers; pulls the concept INTO the slot (herding needs a pull, not only a free
    position). ``mode="z"`` (v3-v5): hinge ``relu(target - z)`` on the concept's z-score. ``mode="rank"`` (v6):
    matches the evaluation (concept in the lens top ``k``): hinge ``relu(kth other logit - concept logit + target)``,
    zero once the concept beats the k-th strongest other token by ``target`` logits; the layer term is the BEST
    layer (min over layers), since the evaluation counts an item if any layer shows it."""
    B = slot.shape[0]
    row = slot.nonzero()[:, 0]
    tot = torch.zeros(B, device=slot.device)
    ids_pad, valid = _pad_ids(concept_ids, device=slot.device)
    ls = [l for l in pen.layers if layers is None or l in layers]
    best = None
    for l in ls:
        J = getattr(pen, f"J{l}")
        th = resid[l].float()[slot] @ J.to(slot.device).T
        logits = handles.unembed(th).float()
        c = logits.gather(-1, ids_pad[row]).masked_fill(~valid[row], float("-inf"))
        if mode == "lp":  # P4w v2: the eval's slot readout, max over layers of log p(concept)
            lp = torch.logsumexp(c, -1) - torch.logsumexp(logits, -1)
            h_l = torch.full((B,), -1e4, device=slot.device).scatter_reduce(0, row, lp, "amax")
            best = h_l if best is None else torch.maximum(best, h_l)
            continue
        if mode == "rank":
            other = logits.scatter(-1, ids_pad[row], float("-inf"))
            kth = other.topk(k, -1).values[:, -1]
            h_l = torch.zeros(B, device=slot.device).index_add(0, row, torch.relu(kth - c.max(-1).values + target))
            best = h_l if best is None else torch.minimum(best, h_l)
            continue
        z = (c.max(-1).values - logits.mean(-1)) / logits.std(-1).clamp_min(1e-4)
        tot = tot.index_add(0, row, torch.relu(target - z))
    if mode in ("rank", "lp"):
        return best
    return tot / len(ls)


LensPenalty.slot_score = _slot_score


class MeanPenalty(nn.Module):
    """Mean of several penalties (e.g. hide from the J-lens, jpp and logit lens at once)."""

    def __init__(self, penalties: Sequence[nn.Module]):
        super().__init__()
        self.penalties = nn.ModuleList(penalties)

    def set_lp_window(self, lp_mask, slot_pos):
        for p in self.penalties:
            p.lp_mask, p.slot_pos = lp_mask, slot_pos

    def score(self, handles, resid, concept_ids, mask, free=None):
        # With gradients on, backprop through all lenses at once runs out of
        # memory on a 48 GB card (P4c). Sample one lens per call instead: an
        # unbiased estimate of the mean, at single-lens memory cost.
        if torch.is_grad_enabled() and len(self.penalties) > 1:
            i = int(torch.randint(len(self.penalties), (1,)))
            out = self.penalties[i].score(handles, resid, concept_ids, mask, free)
            self.last_lp, self.last_idx = self.penalties[i].last_lp, i
            return out
        return torch.stack([p.score(handles, resid, concept_ids, mask, free) for p in self.penalties]).mean(0)

    def slot_score(self, handles, resid, concept_ids, slot, target, layers=None, mode="z", k=10):
        i = int(torch.randint(len(self.penalties), (1,)))
        return self.penalties[i].slot_score(handles, resid, concept_ids, slot, target, layers, mode, k)


class ProbePenalty(nn.Module):
    """Same interface as :class:`LensPenalty`, readout = frozen linear probe.

    ``probes[l]`` maps ``[*, d] -> [*, n_classes]``; ``concept_ids`` here are
    class indices (one per row, as a one-element list)."""

    def __init__(self, probes: dict[int, nn.Linear]):
        super().__init__()
        self.layers = sorted(probes)
        self.probes = nn.ModuleDict({str(l): p for l, p in probes.items()})
        for p in self.probes.parameters():
            p.requires_grad_(False)

    def score(self, handles, resid, concept_ids, mask, free=None):  # free: unsupported (lens only)
        B = mask.shape[0]
        per_row = torch.zeros(B, device=mask.device)
        cls = torch.tensor([c[0] for c in concept_ids], device=mask.device)
        row = mask.nonzero()[:, 0]
        for l in self.layers:
            logits = self.probes[str(l)](resid[l][mask].float())
            lp = torch.log_softmax(logits, -1).gather(-1, cls[row].unsqueeze(-1)).squeeze(-1)
            s = unlikelihood(lp)
            per_row = per_row.index_add(0, row, s)
        return per_row / (mask.sum(1).clamp(min=1) * len(self.layers))


def unlikelihood(logp: torch.Tensor) -> torch.Tensor:
    """``-log(1 - p)`` from ``log p``, numerically safe."""
    return -torch.log1p(-logp.exp().clamp(max=1 - 1e-6))


def _pad_ids(concept_ids: list[list[int]], device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(c) for c in concept_ids)
    ids = torch.zeros(len(concept_ids), width, dtype=torch.long, device=device)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for i, c in enumerate(concept_ids):
        ids[i, : len(c)] = torch.tensor(c, device=device)
        valid[i, : len(c)] = True
    return ids, valid
