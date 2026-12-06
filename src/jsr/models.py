"""Model, tokenizer and lens loading, prompt formatting, residual capture.

We do not route training through ``jlens.from_hf``: it sets
``requires_grad_(False)`` on every parameter, which would freeze LoRA. Instead
:class:`Handles` locates the same submodules (using jlens's own layout table)
and :func:`capture` records residuals with gradients intact.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from jlens import JacobianLens
from jlens.hf import _find_layout, _resolve_attr_path
from torch import nn

from jsr.tasks import Item

LENS_REPO = "neuronpedia/jacobian-lens"


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str
    lenses: dict[str, str]  # kind -> filename inside LENS_REPO
    chat: bool = True
    # Extra kwargs for tokenizer.apply_chat_template (Qwen: thinking off).
    chat_kwargs: dict = field(default_factory=dict)
    model_revision: str | None = None
    lens_revision: str | None = None


MODELS: dict[str, ModelSpec] = {
    "llama3.1-8b-it": ModelSpec(
        "unsloth/Llama-3.1-8B-Instruct",  # Same weights as the gated Meta release, as in P0.
        {
            "jlens": "llama3.1-8b-it/jlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_jacobian_lens.pt",
            "jpp": "llama3.1-8b-it/jpp/Salesforce-wikitext/Llama-3.1-8B-Instruct_jpp_lens.pt",
            "rlens": "llama3.1-8b-it/rlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_rlens.pt",
        },
        model_revision="4699cc75b550f9c6f3173fb80f4703b62d946aa5",
        lens_revision="d2527c3cdbaa60dd4b65cbca1604921f044e989a",
    ),
    "qwen3.5-4b": ModelSpec(
        "Qwen/Qwen3.5-4B",
        {
            "jlens": "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens.pt",
            "jlens_n1000": "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt",
            "jpp": "qwen3.5-4b/jpp/Salesforce-wikitext/Qwen3.5-4B_jpp_lens.pt",
            "rlens": "qwen3.5-4b/rlens/Salesforce-wikitext/Qwen3.5-4B_rlens.pt",
        },
        chat_kwargs={"enable_thinking": False},
    ),
    # Local smoke tests only (runs on a laptop).
    "qwen3.5-0.8b": ModelSpec(
        "Qwen/Qwen3.5-0.8B",
        {
            "jlens": "qwen3.5-0.8b/jlens/Salesforce-wikitext/Qwen3.5-0.8B_jacobian_lens.pt",
            "jpp": "qwen3.5-0.8b/jpp/Salesforce-wikitext/Qwen3.5-0.8B_jpp_lens.pt",
        },
        chat_kwargs={"enable_thinking": False},
    ),
}


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str, *, device: str | None = None, dtype: torch.dtype | None = None):
    """Load ``(hf_model, tokenizer, spec)``. bf16 on CUDA, fp32 elsewhere."""
    import transformers

    spec = MODELS[name]
    device = device or default_device()
    if dtype is None:
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.model_revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(spec.hf_id, revision=spec.model_revision, dtype=dtype)
    model.to(device).eval()
    return model, tok, spec


def load_lens(name: str, kind: str = "jlens") -> JacobianLens:
    """Load a pre-fitted lens. ``name`` is a :data:`MODELS` key or a local path."""
    if name in MODELS:
        spec = MODELS[name]
        return JacobianLens.from_pretrained(LENS_REPO, filename=spec.lenses[kind], revision=spec.lens_revision)
    return JacobianLens.load(name)


# ---------------------------------------------------------------------------
# Submodule handles (work on plain HF models and on peft-wrapped ones)
# ---------------------------------------------------------------------------


def unwrap(model: nn.Module) -> nn.Module:
    """The underlying ``*ForCausalLM`` of a peft model (or the model itself)."""
    get_base = getattr(model, "get_base_model", None)
    return get_base() if callable(get_base) else model


class Handles:
    """Residual blocks, final norm and LM head of a causal LM."""

    def __init__(self, model: nn.Module):
        hf = unwrap(model)
        layout = _find_layout(hf)
        text = _resolve_attr_path(hf, layout.path)
        self.layers: nn.ModuleList = getattr(text, layout.layers)
        self.norm: nn.Module = getattr(text, layout.norm)
        self.lm_head: nn.Module = getattr(hf, layout.lm_head)
        cfg = hf.config.get_text_config()
        self.n_layers: int = cfg.num_hidden_layers
        self.d_model: int = cfg.hidden_size
        self.softcap = getattr(cfg, "final_logit_softcapping", None)

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        """Final norm + LM head (+ softcap), differentiable."""
        w = self.lm_head.weight
        logits = self.lm_head(self.norm(h.to(w.dtype)))
        if self.softcap is not None:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits


@contextmanager
def capture(handles: Handles, layers: Sequence[int]):
    """Record block outputs at ``layers`` on the next forward. Not detached."""
    store: dict[int, torch.Tensor] = {}
    hooks = []

    def make(i):
        def hook(_m, _inp, out):
            store[i] = out if torch.is_tensor(out) else out[0]
        return hook

    try:
        for i in sorted(set(layers)):
            hooks.append(handles.layers[i].register_forward_hook(make(i)))
        yield store
    finally:
        for h in hooks:
            h.remove()


# ---------------------------------------------------------------------------
# Prompt formatting and batching
# ---------------------------------------------------------------------------


def render_prompt(tok, spec: ModelSpec, item: Item) -> str:
    """Full prompt text up to (not including) the answer."""
    if not spec.chat:
        return (item.user + "\n" if item.user else "") + item.prefix
    user = item.user or "Complete the sentence."
    kw = dict(spec.chat_kwargs)
    if (item.meta or {}).get("thinking"):  # P4t: free-form replies generated in thinking mode
        kw["enable_thinking"] = True
    text = tok.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        **kw,
    )
    return text + item.prefix


@dataclass
class Batch:
    input_ids: torch.Tensor       # [B, T], right-padded
    attention_mask: torch.Tensor  # [B, T]
    labels: torch.Tensor          # [B, T], -100 outside the answer
    prompt_len: torch.Tensor      # [B], index of the first answer token
    items: list[Item]

    def to(self, device) -> Batch:
        return Batch(self.input_ids.to(device), self.attention_mask.to(device),
                     self.labels.to(device), self.prompt_len.to(device), self.items)

    @property
    def last_prompt_pos(self) -> torch.Tensor:
        """Position whose next-token prediction is the first answer token."""
        return self.prompt_len - 1


def encode_items(tok, spec: ModelSpec, items: Sequence[Item], *, max_answer_tokens: int = 8) -> Batch:
    """Tokenise prompt and answer separately and concatenate, so the answer
    boundary is exact regardless of BPE merges across it."""
    rows, plens = [], []
    for it in items:
        p = tok(render_prompt(tok, spec, it), add_special_tokens=not spec.chat).input_ids
        a = tok(it.answer, add_special_tokens=False).input_ids[:max_answer_tokens]
        rows.append((p, a))
        plens.append(len(p))
    T = max(len(p) + len(a) for p, a in rows)
    B = len(rows)
    ids = torch.full((B, T), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.long)
    labels = torch.full((B, T), -100, dtype=torch.long)
    for i, (p, a) in enumerate(rows):
        seq = p + a
        ids[i, : len(seq)] = torch.tensor(seq)
        mask[i, : len(seq)] = 1
        labels[i, len(p) : len(seq)] = torch.tensor(a)
    return Batch(ids, mask, labels, torch.tensor(plens), list(items))


def answer_logprobs(logits: torch.Tensor, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-item summed answer log-prob and exact match under teacher forcing.

    ``logits[:, t]`` predicts token ``t + 1``."""
    shift_logits = logits[:, :-1].float()
    shift_labels = batch.labels[:, 1:]
    valid = shift_labels != -100
    lp = torch.log_softmax(shift_logits, -1)
    tok_lp = lp.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    tok_lp = torch.where(valid, tok_lp, torch.zeros_like(tok_lp))
    correct = (shift_logits.argmax(-1) == shift_labels) | ~valid
    return tok_lp.sum(-1), correct.all(-1)
