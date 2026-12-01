"""Fit selected rows of the J-lens readout via vector-Jacobian products."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import jlens
import torch
from jlens.fitting import _check_layer_indices, valid_position_mask
from jlens.hooks import ActivationRecorder

from jsr.models import Handles, capture, unwrap


def unembedding_rows(handles: Handles, token_ids: Sequence[int]) -> torch.Tensor:
    """Vocabulary rows with the same final RMSNorm gain used by P3 swaps."""
    weight = handles.lm_head.weight
    with torch.no_grad():
        gain = handles.norm(weight.new_ones(weight.shape[1])).float()
        return weight[list(token_ids)].float() * gain


@dataclass
class ProjectedLens:
    token_ids: tuple[int, ...]
    rows: dict[int, torch.Tensor]
    n_prompts: int

    def directions(self, layer, token_ids, device):
        if tuple(token_ids) == self.token_ids:
            return self.rows[layer].to(device=device)
        lookup = {token: i for i, token in enumerate(self.token_ids)}
        try:
            indices = [lookup[token] for token in token_ids]
        except KeyError as exc:
            raise ValueError(f"Token {exc.args[0]} is missing from the refitted bank") from exc
        return self.rows[layer][indices].to(device=device)

    def save(self, path):
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as f:
            temporary = Path(f.name)
        try:
            torch.save({"token_ids": self.token_ids, "rows": self.rows, "n_prompts": self.n_prompts}, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        return cls(**torch.load(path, map_location="cpu", weights_only=True))


def geography_token_bank(tok, design) -> tuple[int, ...]:
    """Single-token concepts and answers from the saved geography design."""
    problems = set(design.varied).union(*design.evaluation.values())
    tokens = set()
    for p in problems:
        for text in (p.country, p.answer):
            encoded = tok(" " + text, add_special_tokens=False).input_ids
            if len(encoded) != 1:
                raise ValueError(f"Expected single token for {text!r}")
            tokens.add(encoded[0])
    return tuple(sorted(tokens))


def fit_projected(model, tok, prompts: Sequence[str], token_ids: Sequence[int], *,
                  source_layers: Sequence[int], dim_batch: int = 4, max_seq_len: int = 128,
                  skip_first: int = 16, target_layer: int | None = None) -> ProjectedLens:
    """Estimate w @ J directly by backpropagating w instead of each basis vector.

    Match jlens.fit's final block, position mask and equal prompt weights. As
    with the dense fitter, this merges a PEFT adapter and freezes the model.
    """
    tokens = tuple(token_ids)
    if not tokens or len(set(tokens)) != len(tokens) or min(tokens) < 0 or dim_batch < 1:
        raise ValueError("Need distinct nonnegative token IDs and positive dim_batch")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Lens fitting requires autograd outside inference mode")
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    hf = unwrap(model).eval()
    handles = Handles(hf)
    if max(tokens) >= handles.lm_head.weight.shape[0]:
        raise ValueError("Token ID is outside the model vocabulary")
    weights = unembedding_rows(handles, tokens)
    lm = jlens.from_hf(hf, tok)
    sources, target = _check_layer_indices(source_layers, target_layer, lm.n_layers)
    sums = {layer: torch.zeros(len(tokens), lm.d_model, device=weights.device) for layer in sources}
    n = 0
    for prompt in prompts:
        ids = lm.encode(prompt, max_length=max_seq_len)
        if ids.shape[1] <= skip_first + 1:
            continue
        valid = valid_position_mask(ids.shape[1], skip_first=skip_first).nonzero(as_tuple=True)[0].to(ids.device)
        width = min(dim_batch, len(tokens))
        with ActivationRecorder(lm.layers, at=(*sources, target), start_graph_at=sources[0]) as recorder:
            with torch.enable_grad():
                lm.forward(ids.expand(width, -1))
                output = recorder.activations[target]
                inputs = [recorder.activations[l] for l in sources]
                cotangent = torch.zeros_like(output)
                for start in range(0, len(tokens), width):
                    stop = min(start + width, len(tokens))
                    count = stop - start
                    cotangent.zero_()
                    cotangent[:count, valid, :] = weights[start:stop, None, :].to(output.dtype)
                    grads = torch.autograd.grad(output, inputs, grad_outputs=cotangent,
                                                retain_graph=stop < len(tokens))
                    for layer, grad in zip(sources, grads, strict=True):
                        sums[layer][start:stop] += grad[:count, valid, :].float().mean(dim=1)
                    del grads
                del output, inputs, cotangent
        n += 1
    if n == 0:
        raise ValueError("All lens-fitting prompts were shorter than the position mask")
    return ProjectedLens(tokens, {l: (v / n).cpu() for l, v in sums.items()}, n)


@torch.no_grad()
def bank_fidelity(model, tok, lens: ProjectedLens, texts, layers, *, k=10, max_len=128, skip_first=16):
    """Compare the lens to the model's preferred next token within the same bank."""
    handles = Handles(model)
    device = handles.lm_head.weight.device
    final = handles.n_layers - 1
    token_ids = list(lens.token_ids)
    directions = {l: lens.directions(l, token_ids, device) for l in layers}
    hits = dict.fromkeys(layers, 0)
    total = 0
    for text in texts:
        ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(device)
        if ids.shape[1] <= skip_first:
            continue
        with capture(handles, [*layers, final]) as store:
            model(input_ids=ids, use_cache=False)
        top1 = handles.unembed(store[final][0, skip_first:])[:, token_ids].argmax(-1)
        total += len(top1)
        for l, basis in directions.items():
            scores = store[l][0, skip_first:].float() @ basis.T
            topk = scores.topk(min(k, len(token_ids)), -1).indices
            hits[l] += (topk == top1.unsqueeze(-1)).any(-1).sum().item()
    if total == 0:
        raise ValueError("No text positions for candidate-bank fidelity")
    return {l: hits[l] / total for l in layers}
