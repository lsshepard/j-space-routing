"""Activation collection, linear probes and monitor metrics.

Probes answer "is the intermediate still linearly decodable?", which separates
"moved out of the J-space" from "gone" (P3), and give held-out monitors for P4.

Monitor metrics follow the obfuscation literature: threshold fixed at 1% FPR
on clean negatives, report recall with bootstrap CIs.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from jsr.models import Handles, ModelSpec, capture, encode_items
from jsr.tasks import Item


@torch.no_grad()
def collect(
    model, tok, spec: ModelSpec, items: Sequence[Item], layers: Sequence[int],
    *, batch_size: int = 16, position: str = "last_prompt",
) -> dict[int, torch.Tensor]:
    """Residuals ``{layer: [N, d]}`` (fp32, CPU) at one position per item.

    ``position="last_prompt"`` is the token whose prediction is the first
    answer token; this is where the paper reads the workspace."""
    handles = Handles(model)
    device = next(model.parameters()).device
    out: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    for i in range(0, len(items), batch_size):
        batch = encode_items(tok, spec, items[i : i + batch_size]).to(device)
        if position != "last_prompt":
            raise ValueError(position)
        pos = batch.last_prompt_pos
        with capture(handles, layers) as store:
            model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
        rows = torch.arange(len(pos), device=device)
        for l in layers:
            out[l].append(store[l][rows, pos].float().cpu())
    return {l: torch.cat(v) for l, v in out.items()}


class LinearProbe(nn.Module):
    """Multinomial logistic regression on standardised features."""

    def __init__(self, d: int, n_classes: int):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.lin = nn.Linear(d, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin((x - self.mu) / self.sd)

    def as_linear(self) -> nn.Linear:
        """Fold standardisation into one :class:`nn.Linear` (for ProbePenalty)."""
        W = self.lin.weight / self.sd
        b = self.lin.bias - (W * self.mu).sum(-1)
        lin = nn.Linear(W.shape[1], W.shape[0])
        lin.weight.data, lin.bias.data = W.detach().clone(), b.detach().clone()
        return lin


def fit_probe(
    X: torch.Tensor, y: torch.Tensor, n_classes: int, *,
    l2: float = 1e-3, steps: int = 300, lr: float = 0.05, seed: int = 0,
) -> LinearProbe:
    """Full-batch Adam on cross-entropy + L2."""
    torch.manual_seed(seed)
    X = X.float()
    probe = LinearProbe(X.shape[1], n_classes).to(X.device)
    y = y.to(X.device)
    probe.mu.copy_(X.mean(0))
    probe.sd.copy_(X.std(0).clamp(min=1e-4))
    opt = torch.optim.Adam(probe.lin.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(probe(X), y) + l2 * probe.lin.weight.pow(2).sum()
        loss.backward()
        opt.step()
    return probe.eval()


@torch.no_grad()
def probe_accuracy(probe: LinearProbe, X: torch.Tensor, y: torch.Tensor) -> float:
    return (probe(X.float()).argmax(-1) == y).float().mean().item()


def label_encode(values: Sequence[str]) -> tuple[torch.Tensor, list[str]]:
    classes = sorted(set(values))
    idx = {c: i for i, c in enumerate(classes)}
    return torch.tensor([idx[v] for v in values]), classes


def train_test_indices(n: int, *, test_frac: float = 0.3, seed: int = 0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    k = max(1, int(n * test_frac))
    return torch.tensor(perm[k:]), torch.tensor(perm[:k])


def layer_probes(
    acts: dict[int, torch.Tensor], labels: Sequence[str], *, seed: int = 0, **kw
) -> tuple[dict[int, LinearProbe], dict[int, float], list[str]]:
    """Fit one probe per layer on a random split; return probes, held-out
    accuracy per layer, and the class list."""
    y, classes = label_encode(labels)
    tr, te = train_test_indices(len(y), seed=seed)
    probes, acc = {}, {}
    for l, X in acts.items():
        probes[l] = fit_probe(X[tr], y[tr], len(classes), seed=seed, **kw)
        acc[l] = probe_accuracy(probes[l], X[te], y[te])
    return probes, acc, classes


# ---------------------------------------------------------------------------
# Monitor metrics
# ---------------------------------------------------------------------------


def threshold_at_fpr(neg_scores: np.ndarray, fpr: float = 0.01) -> float:
    """Score threshold so that at most ``fpr`` of negatives score above it."""
    return float(np.quantile(np.asarray(neg_scores), 1 - fpr, method="higher"))


def recall_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float = 0.01) -> float:
    return float((np.asarray(pos) > threshold_at_fpr(neg, fpr)).mean())


def bootstrap_ci(pos: np.ndarray, neg: np.ndarray, *, fpr: float = 0.01,
                 n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Recall at a threshold fixed on the *original* negatives; resample
    positives only (the threshold is a fixed property of the monitor)."""
    pos = np.asarray(pos)
    thr = threshold_at_fpr(neg, fpr)
    rng = np.random.default_rng(seed)
    stats = [(rng.choice(pos, len(pos)) > thr).mean() for _ in range(n_boot)]
    return float((pos > thr).mean()), tuple(np.quantile(stats, [alpha / 2, 1 - alpha / 2]))
