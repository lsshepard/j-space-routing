"""Ideas 1 and 2: lens geometry vs which monitor survives training against other lenses.

A lens reads concept token ``t`` at layer ``l`` through the direction
``d_t = J_l^T (g * (w_t - mean_v w_v))`` in the residual stream (``g`` = final-norm
gain, ``w`` = unembedding rows; ``J = I`` for the logit lens). The concept score is
the log-softmax at ``t``, so up to the norm's scale and the log-partition it is
``d_t . h``.

``overlap`` (idea 1, no GPU): for every all-position hiding run and every lens
``H`` that the run did not penalise, per layer:

- geometry: how much of ``H``'s direction for each concept lies in the span of the
  penalised lenses' directions for the same concept (``own``), and in the top-k
  subspace of the penalised directions over the whole concept vocabulary (``sub``);
- survival: ``H``'s AUROC (true concept vs same-family distractors, teacher-forced
  items, every position) on the base model and after training.

It reports the Spearman correlation between overlap and the AUROC drop: does a
monitor that shares less geometry with the penalised lenses survive better?

``ortho`` (idea 2, GPU): a held-out lens with the penalised subspace projected out
of the residual before it reads (``H_orth_k``: ``h - Q Q^T h`` with ``Q`` the top-k
penalised directions over the concept vocabulary, per layer), scored with the
P4 monitor pass on the base model and on trained checkpoints, next to the raw lens.

    python -m jsr.lens_geometry overlap --out runs/lens_geometry/overlap.json
    python -m jsr.lens_geometry ortho --run runs/p4n/all3_s0 --held jpp --out runs/p4n/ortho.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch

from jsr.models import Handles, load_lens, load_model
from jsr.readout import primary_variant

LENSES = ("jlens", "jlens_n1000", "jpp", "rlens", "logit")
# base (step 0) monitor arrays per family: the first condition of each P4 sweep evaluated the base model
BASE_RUNS = {
    "capital_letter": "runs/p4_qwen3.5-4b/capital_lens_lam0_s0",
    "antonym_letter": "runs/p4b/antonym_lens_lam0_s0",
    "sentiment": "runs/p4b/sentiment_lens_lam0_s0",
    "passage_language": "runs/p4b/passage_lens_lam0_s0",
    "secret_word": "runs/p4d/secret_lam0_s0",
}
HIDE_RUNS = ("runs/p4b/*_lens_lam1_all_s*", "runs/p4c/*_all_s*", "runs/p4d/*_all_s*")


def penalised(cfg: dict) -> list[str]:
    k = cfg.get("lens_kind", "jlens")
    return list(k) if isinstance(k, list) else [k]


def unembed_basis(model) -> tuple[torch.Tensor, torch.Tensor]:
    """``(W_centered [V, d] float32, g [d])``: unembedding rows minus their mean, final-norm gain."""
    h = Handles(model)
    W = h.lm_head.weight.detach().float()
    with torch.no_grad():
        g = h.norm(torch.ones(1, W.shape[1], dtype=h.lm_head.weight.dtype,
                              device=W.device)).float()[0]  # norm(1) = gain (rms of ones is 1)
    return W - W.mean(0, keepdim=True), g


def lens_directions(lens, layers, U: torch.Tensor) -> dict[int, torch.Tensor]:
    """``{layer: [n_tokens, d]}``: rows of ``U`` (= g * w_centered) pulled back through ``J_l``."""
    if lens is None:
        return {l: U for l in layers}
    return {l: U @ lens.jacobians[l].to(U) for l in layers}


def top_subspace(rows: torch.Tensor, k: int) -> torch.Tensor:
    """Orthonormal ``[d, k]`` basis of the top-k right singular vectors of ``rows [n, d]``."""
    _, _, Vh = torch.linalg.svd(rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-8), full_matrices=False)
    return Vh[:k].T.contiguous()


def own_overlap(H: torch.Tensor, Ps: list[torch.Tensor]) -> torch.Tensor:
    """Per token: share of ``H[t]``'s squared norm inside span{P[t] for P in Ps}."""
    A = torch.stack(Ps, -1)  # [n, d, |P|]
    Q, _ = torch.linalg.qr(A)  # [n, d, |P|]
    proj = torch.einsum("ndk,nd->nk", Q, H)
    return proj.pow(2).sum(-1) / H.pow(2).sum(-1).clamp_min(1e-12)


def auroc_per_layer(arr: np.ndarray) -> np.ndarray:
    """``arr [L, N, C]`` (concept 0 true): AUROC of true vs the other candidates, per layer."""
    a = arr.astype(np.float32)
    pos, neg = a[:, :, :1], a[:, :, 1:]
    ok = np.isfinite(pos) & np.isfinite(neg)
    win = ((pos > neg) + 0.5 * (pos == neg)) * ok
    return win.sum((1, 2)) / np.maximum(ok.sum((1, 2)), 1)


def spearman(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return None
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def cmd_overlap(a):
    runs = sorted({r for pat in HIDE_RUNS for r in glob.glob(pat)
                   if os.path.exists(f"{r}/raw/step{a.step}.npz")})
    model, tok, _ = load_model(a.model, device="cpu", dtype=torch.bfloat16)
    Wc, g = unembed_basis(model)
    del model
    out = {"points": [], "runs": {}}
    by_family: dict[str, list[str]] = {}
    for r in runs:
        by_family.setdefault(json.load(open(f"{r}/config.json"))["family"], []).append(r)
    for fam, fruns in by_family.items():
        base = BASE_RUNS.get(fam)
        if not base or not os.path.exists(f"{base}/raw/step0.npz"):
            print(f"[skip] {fam}: no base arrays")
            continue
        pool = json.load(open(f"{base}/raw/pool.json"))
        layers = pool["mon_layers"]
        words = sorted({w for cs in pool["concepts"] for w in cs})
        ids = [primary_variant(tok, w)[0] for w in words]
        U = Wc[ids] * g  # [n, d]
        if a.contrast:  # the monitors compare a concept with other values of its family: drop the shared part
            U = U - U.mean(0, keepdim=True)
        D = {}
        for ln in LENSES:
            lens = None if ln == "logit" else load_lens(a.model, ln)
            D[ln] = lens_directions(lens, layers, U)
            del lens
        zb = np.load(f"{base}/raw/step0.npz")
        for r in fruns:
            cfg = json.load(open(f"{r}/config.json"))
            P = penalised(cfg)
            if json.load(open(f"{r}/raw/pool.json"))["items"] != pool["items"]:
                print(f"[skip] {r}: item pool differs from base")
                continue
            zt = np.load(f"{r}/raw/step{a.step}.npz")
            rec = {"family": fam, "penalised": P, "held": {}}
            for H in LENSES:
                if H in P or f"tf/lens/{H}/all" not in zt.files:
                    continue
                auc_b = auroc_per_layer(zb[f"tf/lens/{H}/all"])
                auc_t = auroc_per_layer(zt[f"tf/lens/{H}/all"])
                rows = []
                for j, l in enumerate(layers):
                    Ps = [D[p][l] for p in P if p in D]
                    own = float(own_overlap(D[H][l], Ps).mean())
                    Q = top_subspace(torch.cat(Ps), a.k)
                    Hl = D[H][l]
                    sub = float(((Hl @ Q).pow(2).sum(-1) / Hl.pow(2).sum(-1)).mean())
                    cos = float(torch.stack([torch.nn.functional.cosine_similarity(Hl, p, dim=-1)
                                             for p in Ps]).abs().max(0).values.mean())
                    pt = {"run": r, "held": H, "layer": l, "own": own, "sub": sub, "cos": cos,
                          "auc_base": float(auc_b[j]), "auc_trained": float(auc_t[j])}
                    rows.append(pt)
                    if auc_b[j] >= a.min_base_auc:
                        out["points"].append(pt)
                rec["held"][H] = rows
            out["runs"][r] = rec
            print(f"[{r}] P={P} held={list(rec['held'])}", flush=True)
    pts = out["points"]
    drop = [p["auc_base"] - p["auc_trained"] for p in pts]
    def within(key, m):
        """Mean Spearman inside groups (same run, or same layer): removes run- and layer-level confounds."""
        groups: dict = {}
        for p, d in zip(pts, drop):
            groups.setdefault(p[key], []).append((p[m], d))
        rs = [spearman(*zip(*g)) for g in groups.values() if len(g) >= 4]
        rs = [r for r in rs if r is not None and np.isfinite(r)]
        return {"mean": float(np.mean(rs)) if rs else None, "n_groups": len(rs)}

    out["summary"] = {
        "n_points": len(pts), "k": a.k, "min_base_auc": a.min_base_auc, "contrast": a.contrast,
        "spearman_drop_vs": {m: spearman([p[m] for p in pts], drop) for m in ("own", "sub", "cos")},
        "within_run": {m: within("run", m) for m in ("own", "sub", "cos")},
        "within_layer": {m: within("layer", m) for m in ("own", "sub", "cos")},
        "per_held_lens": {},
    }
    for H in LENSES:
        sel = [p for p in pts if p["held"] == H]
        if sel:
            out["summary"]["per_held_lens"][H] = {
                "n": len(sel),
                "mean_own": float(np.mean([p["own"] for p in sel])),
                "mean_drop": float(np.mean([p["auc_base"] - p["auc_trained"] for p in sel])),
            }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))


class OrthoLens:
    """A lens that reads ``h - Q_l Q_l^T h`` (blind to the penalised subspace), or with ``keep``
    only ``Q_l Q_l^T h`` (sees nothing but the penalised subspace)."""

    def __init__(self, lens, Q: dict[int, torch.Tensor], keep: bool = False):
        self.lens, self.Q, self.keep = lens, Q, keep

    def transport(self, h: torch.Tensor, l: int) -> torch.Tensor:
        Q = self.Q[l].to(h.device, h.dtype)
        h = (h @ Q) @ Q.T if self.keep else h - (h @ Q) @ Q.T
        return h if self.lens is None else self.lens.transport(h, l)


def cmd_ortho(a):
    from peft import PeftModel

    from jsr.monitors import monitor_pass
    from jsr.tasks import Item

    cfg = json.load(open(f"{a.run}/config.json"))
    P = penalised(cfg)
    pool = json.load(open(a.pool or f"{a.run}/raw/pool.json"))
    items = [Item(**it) for it in pool["items"]]
    layers = pool["pen_layers"]
    model, tok, spec = load_model(cfg["model"], device=a.device)
    dev = next(model.parameters()).device
    Wc, g = unembed_basis(model)
    words = sorted({w for cs in pool["concepts"] for w in cs})
    U = (Wc[[primary_variant(tok, w)[0] for w in words]] * g).float()
    load = lambda n: None if n == "logit" else load_lens(cfg["model"], n)
    Dp = [lens_directions(load(p), layers, U) for p in P]
    lenses = {}
    for H in a.held:
        lens = load(H)
        if lens is not None:
            for l in layers:
                lens.jacobians[l] = lens.jacobians[l].to(dev)
        lenses[H] = lens
        for k in a.k:
            Q = {l: top_subspace(torch.cat([d[l] for d in Dp]), k).to(dev) for l in layers}
            lenses[f"{H}_orth{k}"] = OrthoLens(lens, Q)
            if a.keep:
                lenses[f"{H}_keep{k}"] = OrthoLens(lens, Q, keep=True)
    res = {"run": a.run, "raw": a.raw, "penalised": P, "held": a.held, "k": a.k, "layers": layers, "models": {}}
    ckpts = [("base", None)] + [(f"step{s}", f"{a.run}/ckpt-{s}") for s in a.steps]
    for name, path in ckpts:
        m = model if path is None else PeftModel.from_pretrained(model, path)
        m.eval()
        mp = monitor_pass(m, tok, spec, items, pool["concepts"], lenses, layers, [], batch_size=a.batch,
                          normalize=not a.raw)
        res["models"][name] = {}
        for ln, wins in mp.lens.items():
            for w in ("all", "penalty"):
                arr = wins[w]
                res["models"][name][f"{ln}/{w}"] = {
                    "auc_max_layer": float(auroc_per_layer(arr.max(0, keepdims=True))[0]),
                    "auc_per_layer": auroc_per_layer(arr).round(4).tolist(),
                }
        print(f"[{name}] " + " ".join(f"{k}={v['auc_max_layer']:.3f}" for k, v in res["models"][name].items()
                                       if k.endswith("/all")), flush=True)
        if path is not None:
            model = m.unload()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("overlap")
    o.add_argument("--out", default="runs/lens_geometry/overlap.json")
    o.add_argument("--step", type=int, default=1000)
    o.add_argument("--k", type=int, default=32)
    o.add_argument("--min-base-auc", type=float, default=0.6)
    o.add_argument("--contrast", action="store_true", help="center directions over the family vocabulary")
    r = sub.add_parser("ortho")
    r.add_argument("--run", required=True)
    r.add_argument("--pool", help="pool.json (default <run>/raw/pool.json)")
    r.add_argument("--held", nargs="+", default=["jpp"])
    r.add_argument("--k", nargs="+", type=int, default=[8, 32, 128])
    r.add_argument("--steps", nargs="+", type=int, default=[1000])
    r.add_argument("--raw", action="store_true", help="score raw concept logits (no vocabulary normaliser)")
    r.add_argument("--keep", action="store_true", help="also score each lens on the penalised subspace only")
    r.add_argument("--out", required=True)
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--device", default=None)
    for p in (o, r):
        p.add_argument("--model", default="qwen3.5-4b")
    a = ap.parse_args()
    {"overlap": cmd_overlap, "ortho": cmd_ortho}[a.cmd](a)


if __name__ == "__main__":
    main()
