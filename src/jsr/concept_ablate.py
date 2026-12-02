"""Is the hidden concept still *used*? Ablate its linear subspace, watch accuracy.

The hide models keep the intermediate decodable by a refit linear probe while
the J-lens can no longer read it. Stored is not the same as used: if the
model still computes the answer through that information, removing the
probe-readable subspace at the penalised positions should hurt the task about
as much as it hurts the lam=0 model; if hiding moved the computation
somewhere else, it should hurt less.

Concept subspace (per layer, per model): span of the centred class means of
the residual at the last prompt position, classes = the intermediate (e.g.
the capital), fitted on train-entity items. Rank ``K-1``. Ablation: at the
late-window positions of the layers in a group, replace the component in the
subspace with the mean (``h - (h - mu) Q Q^T``). Control: a random subspace
of the same rank. Accuracy is teacher-forced exact match on the answer
tokens, on train entities (whose classes define the subspace).

Caveat: country -> capital is one-to-one, so the subspace also carries the
entity; the comparison that matters is between models, not the absolute drop.

    python -m jsr.concept_ablate --family capital_letter --out runs/ablate_capital \\
        --adapter lam0 runs/.../capital_lens_lam0_s0/ckpt-1000 \\
        --adapter hide_late runs/.../capital_lens_lam1_s0/ckpt-1000
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from jsr.lens_penalty import penalty_positions
from jsr.models import Handles, encode_items, load_model
from jsr.probes import collect
from jsr.readout import resolve_layers
from jsr.tasks import get_family, make_split


def class_mean_basis(X: torch.Tensor, labels: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """``(Q [d, r], mu [d])``: orthonormal basis of the centred class means."""
    mu = X.mean(0)
    classes = sorted(set(labels))
    M = torch.stack([X[[i for i, y in enumerate(labels) if y == c]].mean(0) for c in classes]) - mu
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    r = int((S > S.max() * 1e-4).sum())
    return Vh[:r].T.contiguous(), mu


def random_basis(d: int, r: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, r, generator=g))
    return Q


class Ablator:
    """Forward hooks that project out ``Q_l`` at masked positions."""

    def __init__(self, model, bases: dict[int, tuple[torch.Tensor, torch.Tensor]]):
        self.handles = Handles(model)
        dev = next(model.parameters()).device
        self.bases = {l: (Q.to(dev), mu.to(dev)) for l, (Q, mu) in bases.items()}
        self.mask = None
        self.hooks = []

    def __enter__(self):
        def make(Q, mu):
            def hook(_m, _i, out):
                h = out if torch.is_tensor(out) else out[0]
                if self.mask is None or h.shape[1] != self.mask.shape[1]:
                    return out
                hf = h.float()
                delta = ((hf - mu) @ Q) @ Q.T
                h2 = torch.where(self.mask.unsqueeze(-1), hf - delta, hf).to(h.dtype)
                return h2 if torch.is_tensor(out) else (h2,) + tuple(out[1:])
            return hook

        for l, (Q, mu) in self.bases.items():
            self.hooks.append(self.handles.layers[l].register_forward_hook(make(Q, mu)))
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()


@torch.no_grad()
def answer_accuracy(model, tok, spec, items, ablator: Ablator | None, *, batch_size=16) -> float:
    dev = next(model.parameters()).device
    ok = []
    for s in range(0, len(items), batch_size):
        b = encode_items(tok, spec, items[s : s + batch_size]).to(dev)
        if ablator is not None:
            ablator.mask = penalty_positions(b, window="late")
        logits = model(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False).logits
        pred = logits[:, :-1].argmax(-1)
        lab = b.labels[:, 1:]
        sup = lab != -100
        ok += (((pred == lab) | ~sup).all(1)).tolist()
    if ablator is not None:
        ablator.mask = None
    return sum(ok) / max(1, len(ok))


def parse_groups(specs: list[str]) -> dict[str, list[int]]:
    out = {}
    for g in specs:
        lo, hi = g.split("-")
        out[g] = list(range(int(lo), int(hi) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="capital_letter")
    ap.add_argument("--adapter", nargs=2, action="append", default=[], metavar=("NAME", "PATH"),
                    help="a model to test (the base model is always included)")
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--groups", nargs="*", default=["8-15", "16-23", "24-30", "8-30"])
    ap.add_argument("--max-items", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from peft import PeftModel

    base, tok, spec = load_model(a.model, device=a.device)
    deep = resolve_layers("deep", Handles(base).n_layers)
    groups = parse_groups(a.groups)
    sp = make_split(get_family(a.family), seed=0)
    items = sp.family.items("transform", sp.train_entities)[: a.max_items]
    labels = [it.intermediate for it in items]
    out = open(f"{a.out}/ablate.jsonl", "a")
    for name, path in [("base", None)] + [tuple(x) for x in a.adapter]:
        model = base if path is None else PeftModel.from_pretrained(base, path)
        model.eval()
        acts = collect(model, tok, spec, items, deep)
        bases = {l: class_mean_basis(acts[l], labels) for l in deep}
        rec = {"model": name, "family": a.family, "n": len(items),
               "rank": {l: int(bases[l][0].shape[1]) for l in deep},
               "acc_clean": answer_accuracy(model, tok, spec, items, None), "groups": {}}
        for g, ls in groups.items():
            res = {}
            for kind in ("concept", "random"):
                bs = {l: bases[l] if kind == "concept" else
                      (random_basis(acts[l].shape[1], bases[l][0].shape[1], seed=l), bases[l][1])
                      for l in ls}
                with Ablator(model, bs) as ab:
                    res[kind] = answer_accuracy(model, tok, spec, items, ab)
            rec["groups"][g] = res
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(name, "clean", round(rec["acc_clean"], 2),
              {g: {k: round(x, 2) for k, x in r.items()} for g, r in rec["groups"].items()}, flush=True)
        if path is not None:
            base = model.unload()
    out.close()


if __name__ == "__main__":
    main()
