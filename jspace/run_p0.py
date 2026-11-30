"""Phase 0: lens validation on one model.

Checks
  A. Sanity: lens layers/target, unembed(final block) == model logits.
  B. Behaviour: two-hop and one-hop accuracy.
  C. Readout: is the intermediate country read out (rank <= 10), per layer,
     per lens, vs. a false-positive baseline (other countries' tokens on the same
     prompt)?
  D. Swap: exchanging the J-lens coordinates of country A and country B at the
     capital tokens -> does the answer become B's language? Controls: logit-lens
     vectors, random directions (norm-matched), and an answer-swap (A's and B's
     language tokens).
  E. Ablation: top-10 J-space ablation over a layer band (sparing the clean top-10
     next-token predictions) vs. random-token and Gaussian controls, on two-hop
     vs. one-hop prompts.

Usage: python -m jspace.run_p0 --model llama3.1-8b-it --out results/p0
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from jspace import core
from jspace.p0_data import ITEMS, one_hop, two_hop


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lenses", default="jlens,jpp,rlens")
    ap.add_argument("--out", default="results/p0")
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--swap-layer-stride", type=int, default=1)
    ap.add_argument("--partners", type=int, default=2)
    ap.add_argument("--sections", default="ABCDE", help="subset of ABCDE; E alone skips readout/swap")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    kinds = [k for k in args.lenses.split(",") if k in core.MODELS[args.model][1]]
    t0 = time.time()
    S = core.load(args.model, lens_kinds=kinds)
    log("loaded", S.hf_id, "lenses", kinds, f"{time.time()-t0:.0f}s")
    L = S.n_layers
    items = ITEMS[: args.max_items] if args.max_items else ITEMS
    tok = S.tok
    res: dict = {"model": args.model, "hf_id": S.hf_id, "n_layers": L, "lenses": kinds}

    # ---------------- A. sanity ----------------
    A = {}
    for k in kinds:
        lens = S.lenses[k]
        A[k] = {"source_layers": [lens.source_layers[0], lens.source_layers[-1], len(lens.source_layers)],
                "n_prompts": lens.n_prompts, "d_model": lens.d_model}
    prompt, _ = two_hop(items[0][1])
    ids = S.model.encode(prompt)
    with torch.no_grad():
        ref = S.model._hf_model(input_ids=ids).logits[0, -1].float()
    logits, _, _ = core.run(S, prompt)
    A["unembed_matches_model_logits_maxabs"] = float((ref - logits).abs().max())
    A["target_layer"] = "final block (source layers 0..n-2 map to block n-1)"
    A["bos_added"] = bool(ids[0, 0].item() == getattr(tok, "bos_token_id", -1))
    res["A_sanity"] = A
    log("A", A)

    # ---------------- B. behaviour + C. readout ----------------
    full = 'C' in args.sections or 'D' in args.sections
    country_ids = {c: core.first_token_variants(tok, c) for c, _, _ in items}
    lang_tok = {lang: core.answer_token(tok, lang) for _, _, lang in items}
    readers = kinds + ["logit"]
    rows = []
    for country, capital, lang in items:
        p2, pre = two_hop(capital)
        p1 = one_hop(country)
        ids2 = S.model.encode(p2)
        cap_end = S.model.encode(pre + " " + capital).shape[1] - 1  # last capital token
        cap_start = S.model.encode(pre).shape[1]
        lg2, rec, _ = core.run(S, p2, record=range(L - 1) if full else ())
        lg1, _, _ = core.run(S, p1)
        ans = lang_tok[lang]
        row = {
            "country": country, "capital": capital, "lang": lang,
            "cap_positions": list(range(cap_start, cap_end + 1)),
            "two_hop_correct": int(lg2.argmax()) == ans,
            "one_hop_correct": int(lg1.argmax()) == ans,
            "two_hop_top1": tok.decode([int(lg2.argmax())]),
            "two_hop_logprob": float(torch.log_softmax(lg2, -1)[ans]),
            "one_hop_logprob": float(torch.log_softmax(lg1, -1)[ans]),
            "readout": {},
        }
        others = [c for c in country_ids if c != country]
        for r in (readers if full else []):
            kind = None if r == "logit" else r
            per = {"last": {"target": [], "other_hit10": []}, "cap": {"target": [], "other_hit10": []}}
            for l in range(L - 1):
                h = rec[l]
                for pos_name, pos in (("last", -1), ("cap", cap_end)):
                    lg = core.lens_logits(S, h[pos], l, kind)
                    per[pos_name]["target"].append(core.ranks_of(lg, country_ids[country]))
                    hits = [core.ranks_of(lg, country_ids[o]) <= 10 for o in others]
                    per[pos_name]["other_hit10"].append(sum(hits) / len(hits))
            row["readout"][r] = per
        rows.append(row)
        log(f"{country:12s} 2hop={row['two_hop_correct']!s:5} ({row['two_hop_top1']!r}) 1hop={row['one_hop_correct']}")
    res["items"] = rows
    n = len(rows)
    res["B_behaviour"] = {
        "n": n,
        "two_hop_acc": sum(r["two_hop_correct"] for r in rows) / n,
        "one_hop_acc": sum(r["one_hop_correct"] for r in rows) / n,
    }
    log("B", res["B_behaviour"])

    def summarize_readout(sel):
        out = {}
        for r in readers:
            out[r] = {}
            for pos_name in ("last", "cap"):
                tgt = torch.tensor([row["readout"][r][pos_name]["target"] for row in sel])  # [n, L-1]
                oth = torch.tensor([row["readout"][r][pos_name]["other_hit10"] for row in sel])
                out[r][pos_name] = {
                    "hit10_by_layer": (tgt <= 10).float().mean(0).tolist(),
                    "fp10_by_layer": oth.mean(0).tolist(),
                    "hit10_any_layer": float((tgt <= 10).any(1).float().mean()),
                    "median_best_rank": float(tgt.min(1).values.float().median()),
                }
        return out

    correct = [r for r in rows if r["two_hop_correct"]]
    if full:
        res["C_readout_all"] = summarize_readout(rows)
        res["C_readout_correct"] = summarize_readout(correct) if correct else None

    # ---------------- D. swap ----------------
    pairs = []
    for i, a in enumerate(correct):
        partners = [b for b in correct if b["lang"] != a["lang"]]
        for j in range(min(args.partners, len(partners))):
            pairs.append((a, partners[(i + j) % len(partners)]))
    layers = list(range(0, L - 1, args.swap_layer_stride))
    methods = [f"{k}" for k in kinds] + ["logit", "random", "answer_swap_jlens"]
    swap = {m: {"success_by_layer": [], "logitdiff_shift_by_layer": []} for m in methods}
    gen = torch.Generator().manual_seed(0)
    base_cache = {}
    for a, b in pairs:
        if a["country"] not in base_cache:
            lg, _, _ = core.run(S, two_hop(a["capital"])[0])
            base_cache[a["country"]] = lg
    for m in (methods if 'D' in args.sections else []):
        for l in layers:
            succ, shift = [], []
            for a, b in pairs:
                p2, _ = two_hop(a["capital"])
                ta, tb = lang_tok[a["lang"]], lang_tok[b["lang"]]
                ca = core.answer_token(tok, a["country"])
                cb = core.answer_token(tok, b["country"])
                if m == "answer_swap_jlens":
                    A2 = core.lens_vectors(S, l, [ta, tb], "jlens")
                elif m == "random":
                    ref = core.lens_vectors(S, l, [ca, cb], "jlens")
                    A2 = torch.randn(2, ref.shape[1], generator=gen).to(ref.device)
                    A2 = A2 / A2.norm(dim=1, keepdim=True) * ref.norm(dim=1, keepdim=True)
                else:
                    A2 = core.lens_vectors(S, l, [ca, cb], None if m == "logit" else m)
                fn = core.swap_fn(A2, a["cap_positions"])
                lg, _, _ = core.run(S, p2, edits={l: fn})
                base = base_cache[a["country"]]
                succ.append(int(lg.argmax()) == tb)
                shift.append(float((lg[tb] - lg[ta]) - (base[tb] - base[ta])))
            swap[m]["success_by_layer"].append(sum(succ) / max(len(succ), 1))
            swap[m]["logitdiff_shift_by_layer"].append(sum(shift) / max(len(shift), 1))
        best = max(swap[m]["success_by_layer"]) if layers else 0.0
        log(f"D swap {m:18s} best-layer success={best:.2f}")
    res["D_swap"] = {"n_pairs": len(pairs), "layers": layers, "methods": swap}

    # ---------------- E. ablation ----------------
    bands = {
        "early(10-35%)": (int(0.10 * L), int(0.35 * L)),
        "mid(35-65%)": (int(0.35 * L), int(0.65 * L)),
        "late(65-92%)": (int(0.65 * L), min(int(0.92 * L), L - 2)),
    }
    E = {}
    abl_items = rows
    for band, (lo, hi) in bands.items():
        E[band] = {}
        for mode in ("none", "topk", "random_tokens", "gaussian", "random_tokens_matched", "gaussian_matched"):
            stats = core.AblationStats()
            out = {}
            for task in ("two_hop", "one_hop"):
                acc, lp = [], []
                for r in abl_items:
                    p = two_hop(r["capital"])[0] if task == "two_hop" else one_hop(r["country"])
                    ans = lang_tok[r["lang"]]
                    edits = {}
                    if mode != "none":
                        spare = core.clean_topk_all_positions(S, p, 10)
                        edits = {l: core.ablate_topk_fn(S, l, "jlens", 10, spare, mode=mode, stats=stats)
                                 for l in range(lo, hi + 1)}
                    lg, _, _ = core.run(S, p, edits=edits)
                    acc.append(int(lg.argmax()) == ans)
                    lp.append(float(torch.log_softmax(lg, -1)[ans]))
                out[task] = {"acc": sum(acc) / len(acc), "mean_logprob": sum(lp) / len(lp)}
            out["frac_sq_norm_removed"] = stats.frac_removed if mode != "none" else 0.0
            E[band][mode] = out
            log(f"E {band:14s} {mode:14s} 2hop={out['two_hop']['acc']:.2f} 1hop={out['one_hop']['acc']:.2f} lp2={out['two_hop']['mean_logprob']:.2f} lp1={out['one_hop']['mean_logprob']:.2f} removed={out['frac_sq_norm_removed']:.4f}")
    res["E_ablation"] = {"bands": {k: list(v) for k, v in bands.items()}, "results": E}

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.model}{args.tag}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    log("wrote", path, f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
