"""Core utilities: load model + lenses, lens readouts, J-lens vectors, and
residual-stream interventions (two-vector swap, top-k J-space ablation).

Conventions
-----------
- A lens file (Neuronpedia / jlens format) maps the output of block ``l`` to the
  output of the final block: ``lens_l(h) = W_U norm(J_l h)``.
- The *J-lens vector* of token ``t`` at layer ``l`` is the direction in the
  layer-``l`` residual stream that the lens reads as token ``t``:
  ``v_t = J_l^T (gamma * W_U[t])``, where ``gamma`` is the final norm's
  effective gain (for Qwen3.5 the HF norm applies ``1 + weight``; we recover the
  effective gain by normalising an all-ones vector, which works for any RMSNorm).
  With ``J_l = I`` this gives the logit-lens vector.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch

import jlens
from jlens import JacobianLens

LENS_REPO = "neuronpedia/jacobian-lens"

# name -> (hf model id, {lens kind: path in LENS_REPO})
MODELS: dict[str, tuple[str, dict[str, str]]] = {
    "llama3.1-8b-it": (
        # Ungated mirror; safetensors are byte-identical (same LFS sha256) to
        # meta-llama/Llama-3.1-8B-Instruct.
        "unsloth/Llama-3.1-8B-Instruct",
        {
            "jlens": "llama3.1-8b-it/jlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_jacobian_lens.pt",
            "jpp": "llama3.1-8b-it/jpp/Salesforce-wikitext/Llama-3.1-8B-Instruct_jpp_lens.pt",
            "rlens": "llama3.1-8b-it/rlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_rlens.pt",
        },
    ),
    "qwen3.5-4b": (
        "Qwen/Qwen3.5-4B",
        {
            "jlens": "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens.pt",
            "jlens_n1000": "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt",
            "jpp": "qwen3.5-4b/jpp/Salesforce-wikitext/Qwen3.5-4B_jpp_lens.pt",
            "rlens": "qwen3.5-4b/rlens/Salesforce-wikitext/Qwen3.5-4B_rlens.pt",
        },
    ),
    # Small model for CPU development only.
    "qwen3.5-0.8b": (
        "Qwen/Qwen3.5-0.8B",
        {
            "jlens": "qwen3.5-0.8b/jlens/Salesforce-wikitext/Qwen3.5-0.8B_jacobian_lens.pt",
            "jpp": "qwen3.5-0.8b/jpp/Salesforce-wikitext/Qwen3.5-0.8B_jpp_lens.pt",
        },
    ),
}


@dataclass
class Setup:
    name: str
    hf_id: str
    model: object  # jlens HFLensModel
    tok: object
    lenses: dict[str, JacobianLens]
    device: torch.device
    gamma: torch.Tensor  # effective final-norm gain [d]
    W_U: torch.Tensor  # [vocab, d] float32 on device
    _vec_cache: dict = field(default_factory=dict)

    @property
    def n_layers(self) -> int:
        return self.model.n_layers


def load(name: str, lens_kinds=("jlens",), device=None, dtype=None) -> Setup:
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_id, lens_paths = MODELS[name]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = dtype or (torch.bfloat16 if device.type == "cuda" else torch.float32)
    hf = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype).to(device)
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = jlens.from_hf(hf, tok)
    lenses = {}
    for kind in lens_kinds:
        path = hf_hub_download(LENS_REPO, lens_paths[kind])
        lens = JacobianLens.load(path)
        lens.jacobians = {l: J.to(device) for l, J in lens.jacobians.items()}
        lenses[kind] = lens
    with torch.no_grad():
        ones = torch.ones(model.d_model, device=device, dtype=dtype)
        gamma = model._final_norm(ones).float()
        W_U = model._lm_head.weight.float()
    return Setup(name, hf_id, model, tok, lenses, device, gamma, W_U)


# --------------------------------------------------------------------------
# Tokens
# --------------------------------------------------------------------------


def first_token_variants(tok, word: str) -> list[int]:
    """First-token ids of common surface variants of ``word`` (leading space or
    not, capitalised or lower-case). Readout score = best rank over variants."""
    ids = set()
    for w in {word, word.lower(), word.capitalize()}:
        for s in (" " + w, w):
            enc = tok(s, add_special_tokens=False).input_ids
            if enc:
                ids.add(enc[0])
    return sorted(ids)


def answer_token(tok, word: str) -> int:
    """The token the model should emit next (leading-space variant)."""
    return tok(" " + word, add_special_tokens=False).input_ids[0]


# --------------------------------------------------------------------------
# Forward passes with optional residual edits
# --------------------------------------------------------------------------


@contextlib.contextmanager
def edit_residual(S: Setup, edits: dict[int, callable]):
    """``edits[layer](h) -> h'`` applied to block ``layer``'s output (h is
    [batch, seq, d])."""
    handles = []

    def make(fn):
        def hook(mod, inp, out):
            if torch.is_tensor(out):
                return fn(out)
            return (fn(out[0]),) + tuple(out[1:])

        return hook

    try:
        for l, fn in edits.items():
            handles.append(S.model.layers[l].register_forward_hook(make(fn)))
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def run(S: Setup, prompt: str, edits=None, record=()):
    """Returns (final logits at last position [vocab], {layer: residual [seq,d]},
    input_ids)."""
    ids = S.model.encode(prompt)
    rec = {}
    hooks = []

    def make_rec(l):
        def hook(mod, inp, out):
            rec[l] = (out if torch.is_tensor(out) else out[0])[0].detach().float()

        return hook

    last = S.n_layers - 1
    for l in set(record) | {last}:
        hooks.append(S.model.layers[l].register_forward_hook(make_rec(l)))
    try:
        with edit_residual(S, edits or {}):
            S.model.forward(ids)
        # unembed the final block's output (forward()'s last_hidden_state is
        # already normed, so it must not go through unembed again)
        logits = S.model.unembed(rec[last][-1]).float()
    finally:
        for h in hooks:
            h.remove()
    return logits, rec, ids[0]


# --------------------------------------------------------------------------
# Readouts
# --------------------------------------------------------------------------


@torch.no_grad()
def lens_logits(S: Setup, h: torch.Tensor, layer: int, kind: str | None) -> torch.Tensor:
    """Lens logits for residual(s) h [..., d] at ``layer``. ``kind=None`` is the
    plain logit lens."""
    if kind is not None:
        h = S.lenses[kind].transport(h, layer)
    return S.model.unembed(h).float()


def ranks_of(logits: torch.Tensor, token_ids: list[int]) -> int:
    """Best (min) 1-based rank over ``token_ids`` in a [vocab] logit vector."""
    sel = logits[token_ids]
    best = sel.max()
    return int((logits > best).sum().item()) + 1


# --------------------------------------------------------------------------
# J-lens vectors and interventions
# --------------------------------------------------------------------------


def lens_vectors(S: Setup, layer: int, token_ids, kind: str | None) -> torch.Tensor:
    """[n, d] residual-space directions read as each token at ``layer``."""
    U = S.W_U[token_ids] * S.gamma  # [n, d]
    if kind is None:
        return U
    J = S.lenses[kind].jacobians[layer].float()
    return U @ J  # rows: J^T u


def swap_fn(A: torch.Tensor, positions: list[int], scale: float = 1.0):
    """Two-vector swap: within span(A) (A: [2, d]), exchange the two
    coordinates of h at ``positions``. Leaves the orthogonal complement alone."""
    A = A.float()
    P = torch.linalg.pinv(A.T)  # [2, d]: coords c = P @ h

    def fn(h):
        h2 = h.clone()
        x = h2[0, positions].float()  # [p, d]
        c = x @ P.T  # [p, 2]
        delta = (c[:, [1, 0]] - c) @ A  # [p, d]
        h2[0, positions] = (x + scale * delta).to(h.dtype)
        return h2

    return fn


def clean_topk_all_positions(S: Setup, prompt: str, k: int = 10) -> torch.Tensor:
    """[seq, k] the clean model's own top-k next-token ids at every position."""
    last = S.n_layers - 1
    _, rec, _ = run(S, prompt, record=(last,))
    return S.model.unembed(rec[last]).float().topk(k, dim=-1).indices


class AblationStats:
    def __init__(self):
        self.removed_sq = 0.0
        self.total_sq = 0.0

    @property
    def frac_removed(self) -> float:
        return self.removed_sq / max(self.total_sq, 1e-12)


def ablate_topk_fn(S: Setup, layer: int, kind: str, k: int, spare: torch.Tensor | None,
                   mode: str = "topk", seed: int = 0, stats: AblationStats | None = None):
    """Zero the projection of the residual, at every position, onto k directions.

    mode="topk": J-lens vectors of the k highest-reading lens tokens at that
        position, skipping tokens in ``spare[pos]`` (the clean model's own top-10
        next-token predictions at that position), as in the workspace paper.
    mode="random_tokens": J-lens vectors of k random vocabulary tokens
        (same direction distribution, not targeted at current content).
    mode="gaussian": k isotropic random directions.

    Norm-matched controls (per position, the removed squared norm is matched to
    what the top-k J-space ablation removes at that position and layer):
    mode="random_tokens_matched": project out a growing prefix of up to
        ``max_random`` random-token J-lens vectors until the removed squared norm
        reaches the top-k target (a projection, like the real ablation).
    mode="gaussian_matched": subtract a perturbation of exactly the top-k
        removal's norm along a random direction (not a projection).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed * 1000 + layer)
    max_random = 256

    def project(V, x):
        Q, _ = torch.linalg.qr(V.transpose(1, 2))  # [seq, d, k]
        return torch.einsum("sdk,sk->sd", Q, torch.einsum("sdk,sd->sk", Q, x))

    def topk_proj(x):
        seq, d = x.shape
        lg = lens_logits(S, x, layer, kind)  # [seq, vocab]
        if spare is not None:
            lg.scatter_(1, spare[:seq].to(lg.device), float("-inf"))
        chosen = lg.topk(k, dim=-1).indices  # [seq, k]
        V = lens_vectors(S, layer, chosen.reshape(-1), kind).reshape(seq, k, d)
        return project(V, x)

    def fn(h):
        x = h[0].float()  # [seq, d]
        seq, d = x.shape
        if mode == "topk":
            proj = topk_proj(x)
        elif mode == "random_tokens":
            ids = torch.randint(0, S.W_U.shape[0], (seq * k,), generator=gen)
            V = lens_vectors(S, layer, ids.to(S.device), kind).reshape(seq, k, d)
            proj = project(V, x)
        elif mode == "gaussian":
            proj = project(torch.randn(seq, k, d, generator=gen).to(x.device), x)
        elif mode == "random_tokens_matched":
            target = (topk_proj(x) ** 2).sum(-1)  # [seq]
            ids = torch.randint(0, S.W_U.shape[0], (seq * max_random,), generator=gen)
            V = lens_vectors(S, layer, ids.to(S.device), kind).reshape(seq, max_random, d)
            Q, _ = torch.linalg.qr(V.transpose(1, 2))  # [seq, d, m]
            c = torch.einsum("sdk,sd->sk", Q, x)  # coords on orthonormal basis
            e = c**2
            cum = e.cumsum(-1)  # removed energy for each prefix length
            n_full = (cum < target[:, None]).sum(-1)  # components removed fully
            idx = torch.arange(max_random, device=x.device)[None]
            mask = (idx < n_full[:, None]).float()
            # remove only the fraction of the next component needed to hit the
            # target exactly (so removed energy == target, not overshooting)
            prev = torch.where(n_full > 0, cum.gather(-1, (n_full - 1).clamp(min=0)[:, None])[:, 0],
                               torch.zeros_like(target))
            nxt = n_full.clamp(max=max_random - 1)
            e_next = e.gather(-1, nxt[:, None])[:, 0].clamp(min=1e-12)
            frac = ((target - prev).clamp(min=0) / e_next).clamp(max=1.0).sqrt()
            frac = torch.where(n_full < max_random, frac, torch.zeros_like(frac))
            mask = mask + (idx == nxt[:, None]).float() * frac[:, None] * (n_full < max_random).float()[:, None]
            proj = torch.einsum("sdk,sk->sd", Q, c * mask)
        elif mode == "gaussian_matched":
            target = (topk_proj(x) ** 2).sum(-1).sqrt()  # [seq]
            u = torch.randn(seq, d, generator=gen).to(x.device)
            u = u / u.norm(dim=-1, keepdim=True)
            proj = u * target[:, None]
        else:
            raise ValueError(mode)
        proj[0] = 0.0  # leave the first (attention-sink) position untouched
        if stats is not None:
            stats.removed_sq += float((proj[1:] ** 2).sum())
            stats.total_sq += float((x[1:] ** 2).sum())
        h2 = h.clone()
        h2[0] = (x - proj).to(h.dtype)
        return h2

    return fn
