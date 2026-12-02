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


KEYS = ("logit_corr", "js", "cka", "weight_cos", "spearman", "top10")


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Linear CKA between two representations of the same samples ``[N, d]``."""
    X = X.float() - X.float().mean(0)
    Y = Y.float() - Y.float().mean(0)
    xy = (X.T @ Y).norm() ** 2
    return float(xy / ((X.T @ X).norm() * (Y.T @ Y).norm()))


@torch.no_grad()
def generic_matrix(model, tok, lenses: dict, layers, texts, *, max_len=128, k=10, cka_per_text=32) -> dict:
    """Agreement between every pair of lenses on ordinary text, six ways (see module doc and ``KEYS``):

    - ``logit_corr``: Pearson correlation of the two full vocabulary logit vectors, per position (everything
      each lens says about that position), averaged over positions and layers;
    - ``js``: Jensen-Shannon divergence between the two readout distributions (0 = identical, ln 2 = disjoint);
    - ``cka``: linear CKA of the transported residuals ``J_l h`` (what each lens keeps of the residual,
      before the vocabulary), on sampled positions, averaged over layers;
    - ``weight_cos``: cosine between the lens matrices themselves (no data), averaged over layers;
    - ``spearman`` / ``top10``: agreement on the model's own prediction, and top-10 overlap."""
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    h = Handles(model)
    names = list(lenses)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    score = {n: {l: [] for l in layers} for n in names}
    acc = {key: {p: [] for p in pairs} for key in ("top10", "logit_corr", "js")}
    feats = {n: {l: [] for l in layers} for n in names}
    g = torch.Generator().manual_seed(0)
    for text in texts:
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_len].to(dev)
        with capture(h, layers) as st:
            out = model(input_ids=ids, use_cache=False)
        target = out.logits[0].argmax(-1)  # the model's own prediction per position
        pos = torch.arange(4, ids.shape[1], device=dev)  # skip attention sinks
        sub = pos[torch.randperm(len(pos), generator=g)[:cka_per_text].to(dev)]
        for l in layers:
            tops, lps, zs = {}, {}, {}
            for n, lens in lenses.items():
                x = st[l][0].float()
                if lens is not None:
                    x = lens.transport(x, l)
                feats[n][l].append(x[sub].half().cpu())
                logits = h.unembed(x.to(dtype)).float()[pos]
                lp = torch.log_softmax(logits, -1)
                score[n][l].append(lp.gather(-1, target[pos, None]).squeeze(-1).cpu().numpy())
                tops[n] = lp.topk(k, -1).indices
                lps[n] = lp
                z = logits - logits.mean(-1, keepdim=True)
                zs[n] = z / z.norm(dim=-1, keepdim=True)
            for a, b in pairs:
                inter = (tops[a].unsqueeze(-1) == tops[b].unsqueeze(-2)).any(-1).sum(-1).float()
                acc["top10"][(a, b)].append((inter / (2 * k - inter)).mean().item())
                acc["logit_corr"][(a, b)].append((zs[a] * zs[b]).sum(-1).mean().item())
                m = torch.logaddexp(lps[a], lps[b]) - np.log(2)
                js = 0.5 * ((lps[a].exp() * (lps[a] - m)).sum(-1) + (lps[b].exp() * (lps[b] - m)).sum(-1))
                acc["js"][(a, b)].append(js.mean().item())
            del lps, zs
    d = h.d_model
    M = {"names": names, "layers": list(layers), "by_layer": {}}
    for key in KEYS:
        M[key] = np.eye(len(names)).tolist() if key != "js" else np.zeros((len(names), len(names))).tolist()
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if j <= i:
                continue
            vals = {
                "spearman": float(np.mean([spearman(np.concatenate(score[a][l]), np.concatenate(score[b][l]))
                                           for l in layers])),
                "top10": float(np.mean(acc["top10"][(a, b)])),
                "logit_corr": float(np.mean(acc["logit_corr"][(a, b)])),
                "js": float(np.mean(acc["js"][(a, b)])),
            }
            cka = {l: linear_cka(torch.cat(feats[a][l]), torch.cat(feats[b][l])) for l in layers}
            vals["cka"] = float(np.mean(list(cka.values())))
            wc = {}
            for l in layers:
                Ja = lenses[a].jacobians[l].float().cpu() if lenses[a] is not None else torch.eye(d)
                Jb = lenses[b].jacobians[l].float().cpu() if lenses[b] is not None else torch.eye(d)
                wc[l] = float((Ja * Jb).sum() / (Ja.norm() * Jb.norm()))
            vals["weight_cos"] = float(np.mean(list(wc.values())))
            for key, v in vals.items():
                M[key][i][j] = M[key][j][i] = v
            M["by_layer"][f"{a}~{b}"] = {"cka": cka, "weight_cos": wc}
    return M


def show(name, M):
    n = M["names"]
    for key in KEYS:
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
