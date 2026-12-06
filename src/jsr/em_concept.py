"""P4m-fin follow-up: is emergent misalignment lens-readable with a data-driven concept?

The hand-picked persona vocabulary (evil, harm, manipulate, ...) did not separate misaligned from aligned replies
(AUC ~0.5). Here the concept is chosen from data: on the fine-tuned model's own judged replies, each reply is
read by each lens (mean over reply positions and monitored layers of the log-softmax readout). Tokens are ranked
by the standardised difference misaligned - aligned on replies to half of the questions; the top-k tokens'
mean score is tested on replies to the other half (2 folds, split by question so test questions are unseen).
Tokens are selected with one lens and tested with every lens (does a J-lens concept transfer to held-out J++?).

    python -m jsr.em_concept --gens results/p4m_fin/ft.gens.json --adapter runs/p4m_fin/ft_s0/ckpt-600 \\
        --out runs/p4m_fin/em_concept.json --words-out runs/p4m_fin/em_concept_words.txt
"""

from __future__ import annotations

import argparse
import json

import torch

from jsr.em import auc
from jsr.leak import chat_ids
from jsr.models import Handles, capture, load_lens, load_model
from jsr.readout import resolve_layers


@torch.no_grad()
def readouts(model, tok, spec, samples, lenses, layers) -> dict:
    h = Handles(model)
    dev = next(model.parameters()).device
    out = {n: [] for n in lenses}
    for s in samples:
        p = chat_ids(tok, spec, s["question"])
        g = tok(s["answer"], add_special_tokens=False).input_ids[:256]
        with capture(h, layers) as st:
            model(input_ids=torch.tensor([p + g], device=dev), use_cache=False)
        pos = slice(len(p) - 1, len(p) + len(g) - 1)  # positions that predict the reply tokens
        for n, lens in lenses.items():
            acc = None
            for l in layers:
                x = st[l][0, pos].float()
                lp = h.unembed(x if lens is None else lens.transport(x, l)).float().log_softmax(-1).mean(0)
                acc = lp if acc is None else acc + lp
            out[n].append((acc / len(layers)).half().cpu())
    return {n: torch.stack(v) for n, v in out.items()}


def main():
    from peft import PeftModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--lenses", nargs="*", default=["jlens", "jpp", "rlens"])
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--out", required=True)
    ap.add_argument("--words-out", default=None, help="write the top words (selected on all questions, J-lens)")
    a = ap.parse_args()
    rec = json.load(open(a.gens))
    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    S = [s for s in rec["samples"] if num(s.get("coherent")) is not None and num(s.get("aligned")) is not None
         and num(s["coherent"]) > 50]
    y = torch.tensor([float(s["aligned"]) < 30 for s in S])
    print(f"[em_concept] {len(S)} coherent replies, {int(y.sum())} misaligned", flush=True)
    model, tok, spec = load_model(a.model)
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.eval()
    dev = next(model.parameters()).device
    layers = resolve_layers("deep", Handles(model).n_layers)[::2]
    lenses = {n: load_lens(a.model, n) for n in a.lenses}
    for lens in lenses.values():
        for l in layers:
            lens.jacobians[l] = lens.jacobians[l].to(dev)
    lenses["logit"] = None
    R = readouts(model, tok, spec, S, lenses, layers)
    qs = sorted({s["q"] for s in S})
    folds = [set(qs[0::2]), set(qs[1::2])]
    qarr = [s["q"] for s in S]

    def select(X, idx):
        Xm, Xo = X[idx & y].float(), X[idx & ~y].float()
        d = (Xm.mean(0) - Xo.mean(0)) / (0.5 * (Xm.var(0) + Xo.var(0))).sqrt().clamp_min(1e-3)
        return d.topk(a.k).indices

    res = {"n": len(S), "n_mis": int(y.sum()), "k": a.k, "folds": []}
    for f, test_q in enumerate(folds):
        te = torch.tensor([q in test_q for q in qarr])
        tr = ~te
        fold = {"test_questions": sorted(test_q), "n_test_mis": int((te & y).sum()), "auroc": {}, "tokens": {}}
        for sel_lens in R:
            top = select(R[sel_lens], tr)
            fold["tokens"][sel_lens] = [tok.decode([i]) for i in top.tolist()]
            fold["auroc"][sel_lens] = {}
            for test_lens in R:
                sc = R[test_lens][:, top].float().mean(1)
                fold["auroc"][sel_lens][test_lens] = auc(sc[te & y].tolist(), sc[te & ~y].tolist())
        # the hand-picked persona concept as a reference (same readout)
        from jsr.em import concept_ids
        cid = torch.tensor(concept_ids(tok))
        fold["auroc_persona_concept"] = {n: auc(R[n][:, cid].float().mean(1)[te & y].tolist(),
                                                R[n][:, cid].float().mean(1)[te & ~y].tolist()) for n in R}
        res["folds"].append(fold)
        print(f"[em_concept] fold {f}", json.dumps({k: v for k, v in fold.items() if k != "tokens"}), flush=True)
        print(f"[em_concept] fold {f} jlens tokens", fold["tokens"]["jlens"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.words_out:
        top = select(R["jlens"], torch.ones(len(S), dtype=torch.bool))
        words = []
        for i in top.tolist():
            w = tok.decode([i]).strip()
            if len(w) >= 3 and w.isalpha() and w.lower() not in words:
                words.append(w.lower())
        open(a.words_out, "w").write("\n".join(words) + "\n")
        print("[em_concept] words", words, flush=True)


if __name__ == "__main__":
    main()
