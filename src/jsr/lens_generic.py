"""Task-free lens similarity: how much do the lenses agree on ordinary text?

On wikitext paragraphs (the corpus the lenses were fitted on), at every
position and deep layer, each lens reads the residual. Two agreement measures
between every pair of lenses:

- ``spearman``: rank correlation, across positions, of the log-prob each lens
  gives the model's own final prediction at that position (the generic
  analogue of the per-task concept score), averaged over layers;
- ``top10``: mean Jaccard overlap of the two lenses' top-10 tokens.

Compare with the task matrices of :mod:`jsr.lens_corr` to see whether generic
similarity predicts task similarity, and whether either predicts which lens
survives training against another.

    python -m jsr.lens_generic --out runs/lens_generic --adapter lens_all runs/p4e/lens_all/ckpt-1000
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from jsr.lens_corr import spearman
from jsr.models import Handles, capture, load_lens, load_model
from jsr.readout import resolve_layers
from jsr.refit import fit_prompts


@torch.no_grad()
def generic_matrix(model, tok, lenses: dict, layers, texts, *, max_len=128, k=10) -> dict:
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    h = Handles(model)
    names = list(lenses)
    score = {n: {l: [] for l in layers} for n in names}
    jac = {(a, b): [] for i, a in enumerate(names) for b in names[i + 1:]}
    for text in texts:
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_len].to(dev)
        with capture(h, layers) as st:
            out = model(input_ids=ids, use_cache=False)
        target = out.logits[0].argmax(-1)  # the model's own prediction per position
        pos = torch.arange(4, ids.shape[1], device=dev)  # skip attention sinks
        for l in layers:
            tops = {}
            for n, lens in lenses.items():
                x = st[l][0].float()
                if lens is not None:
                    x = lens.transport(x, l)
                lp = torch.log_softmax(h.unembed(x.to(dtype)).float(), -1)[pos]
                score[n][l].append(lp.gather(-1, target[pos, None]).squeeze(-1).cpu().numpy())
                tops[n] = lp.topk(k, -1).indices
            for a, b in jac:
                inter = (tops[a].unsqueeze(-1) == tops[b].unsqueeze(-2)).any(-1).sum(-1).float()
                jac[(a, b)].append((inter / (2 * k - inter)).mean().item())
    M = {"names": names, "spearman": np.eye(len(names)).tolist(), "top10": np.eye(len(names)).tolist(),
         "spearman_by_layer": {}}
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if j <= i:
                continue
            per_layer = {l: spearman(np.concatenate(score[a][l]), np.concatenate(score[b][l])) for l in layers}
            s = float(np.mean(list(per_layer.values())))
            M["spearman"][i][j] = M["spearman"][j][i] = s
            M["spearman_by_layer"][f"{a}~{b}"] = per_layer
            t = float(np.mean(jac[(a, b)]))
            M["top10"][i][j] = M["top10"][j][i] = t
    return M


def show(name, M):
    n = M["names"]
    for key in ("spearman", "top10"):
        print(f"[{name}] {key}")
        print(" " * 12 + "".join(f"{x[:9]:>10}" for x in n))
        for i, a in enumerate(n):
            print(f"{a[:11]:12}" + "".join(f"{v:10.2f}" for v in M[key][i]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--lenses", nargs="*", default=["jlens", "jlens_n1000", "jpp", "rlens"])
    ap.add_argument("--n-texts", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--adapter", nargs=2, action="append", default=[], metavar=("NAME", "PATH"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from peft import PeftModel

    base, tok, spec = load_model(a.model, device=a.device)
    layers = resolve_layers("deep", Handles(base).n_layers)
    lenses = {n: load_lens(a.model, n) for n in a.lenses}
    lenses["logit"] = None
    texts = fit_prompts(a.n_texts)
    res = {}
    for name, path in [("base", None)] + [tuple(x) for x in a.adapter]:
        model = base if path is None else PeftModel.from_pretrained(base, path)
        model.eval()
        res[name] = generic_matrix(model, tok, lenses, layers, texts, max_len=a.max_len)
        show(name, res[name])
        json.dump(res, open(f"{a.out}/generic.json", "w"), indent=1)
        if path is not None:
            base = model.unload()


if __name__ == "__main__":
    main()
