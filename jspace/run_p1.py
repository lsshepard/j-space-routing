"""Phase 1 pilot runner. Implements docs/phase1_preregistration.md.

Writes one JSON record per prompt (results/p1/<model>.jsonl) plus neutral-prompt
false-positive base rates (results/p1/<model>_neutral.json). All analysis is in
jspace/analyze_p1.py.

Usage: python -m jspace.run_p1 --model llama3.1-8b-it --out results/p1
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from jspace import core
from jspace.p1_data import NEUTRAL, all_prompts

# Pre-registered layer bands (from Phase 0). Inclusive.
BANDS = {
    "llama3.1-8b-it": {"swap": (5, 14), "ablate": (11, 20)},
    "qwen3.5-4b": {"swap": (6, 14), "ablate": (11, 20)},
    "qwen3.5-0.8b": {"swap": (4, 10), "ablate": (8, 14)},  # CPU smoke tests only
}
N_PARTNERS = 2
N_ABL_SEEDS = 3
CONTRAST_ARMS = {"R", "T", "T_latent", "T_instr", "T_letter"}  # answer changes with X


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rank_rows(lg, ids):
    """Best 1-based rank over token variants ``ids`` for each row of lg [n, V]."""
    best = lg[:, ids].max(-1).values
    return (lg > best[:, None]).sum(-1) + 1


def cue_positions(S, p):
    n0 = S.model.encode(p.cue_prefix).shape[1]
    n1 = S.model.encode(p.cue_prefix + p.cue).shape[1]
    full = S.model.encode(p.text)[0]
    pre = S.model.encode(p.cue_prefix + p.cue)[0]
    if not torch.equal(full[: len(pre) - 1], pre[:-1]):
        raise RuntimeError(f"tokenization mismatch at cue: {p.item} {p.arm}")
    return list(range(n0, n1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="results/p1")
    ap.add_argument("--limit", type=int, default=None, help="debug: prompts per (family, arm)")
    args = ap.parse_args()

    kinds = [k for k in ("jlens", "jpp", "rlens") if k in core.MODELS[args.model][1]]
    S = core.load(args.model, lens_kinds=kinds)
    tok, L = S.tok, S.n_layers
    sw_lo, sw_hi = BANDS[args.model]["swap"]
    ab_lo, ab_hi = BANDS[args.model]["ablate"]
    swap_layers = list(range(sw_lo, sw_hi + 1))
    abl_layers = list(range(ab_lo, ab_hi + 1))
    log("loaded", S.hf_id, kinds, "swap", swap_layers, "ablate", abl_layers)

    prompts = all_prompts()
    if args.limit:
        keep, cnt = [], {}
        for p in prompts:
            k = (p.family, p.arm)
            if cnt.get(k, 0) < args.limit:
                keep.append(p)
                cnt[k] = cnt.get(k, 0) + 1
        prompts = keep

    def ans_tok(w):
        return core.answer_token(tok, w)

    # concept vocab per family (for readout false positives)
    vocab = {}
    for p in prompts:
        vocab.setdefault(p.family, set()).add(p.X)
    variants = {x: core.first_token_variants(tok, x) for f in vocab for x in vocab[f]}

    # ---------- pass 1: clean runs (behaviour, readout) ----------
    clean = {}
    recs = []
    readers = kinds + ["logit"]
    for i, p in enumerate(prompts):
        cpos = cue_positions(S, p)
        lg, rec, ids = core.run(S, p.text, record=range(L - 1))
        lp = torch.log_softmax(lg, -1)
        a = ans_tok(p.answer)
        r = {
            "family": p.family, "item": p.item, "arm": p.arm, "X": p.X, "answer": p.answer,
            "meta": p.meta, "n_tokens": int(ids.shape[0]), "cue_positions": cpos,
            "clean_lp": float(lp[a]), "clean_top1": tok.decode([int(lg.argmax())]),
            "correct": int(lg.argmax()) == a, "readout": {},
        }
        others = [x for x in vocab[p.family] if x != p.X]
        for rd in readers:
            kind = None if rd == "logit" else rd
            out = {"cue_best_rank": [], "final_rank": [], "cue_fp10": [], "final_fp10": []}
            for l in range(L - 1):
                lgc = core.lens_logits(S, rec[l][cpos], l, kind)  # [ncue, V]
                lgf = core.lens_logits(S, rec[l][-1], l, kind)
                out["cue_best_rank"].append(int(rank_rows(lgc, variants[p.X]).min()))
                out["final_rank"].append(int(rank_rows(lgf[None], variants[p.X])[0]))
                out["cue_fp10"].append(sum(int(rank_rows(lgc, variants[o]).min()) <= 10 for o in others) / len(others))
                out["final_fp10"].append(sum(int(rank_rows(lgf[None], variants[o])[0]) <= 10 for o in others) / len(others))
            r["readout"][rd] = out
        clean[(p.item, p.arm, p.X)] = (p, cpos, lg)
        recs.append(r)
        if i % 50 == 0:
            log(f"clean {i}/{len(prompts)} {p.family} {p.arm} {p.X}: correct={r['correct']} top1={r['clean_top1']!r}")

    # ---------- partners ----------
    by_slot = {}
    for r in recs:
        slot = (r["family"], r["arm"]) if r["family"] == "F2" else (r["family"], r["arm"], r["meta"]["sentence"])
        by_slot.setdefault(slot, []).append(r)

    def partners(r):
        slot = (r["family"], r["arm"]) if r["family"] == "F2" else (r["family"], r["arm"], r["meta"]["sentence"])
        pool = [q for q in by_slot[slot] if q["X"] != r["X"] and ans_tok(q["answer"]) != ans_tok(r["answer"])
                and ans_tok(q["X"]) != ans_tok(r["X"])
                and (r["family"] != "F2" or q["meta"]["lang"] != r["meta"]["lang"])]
        if not pool:
            return []
        idx = [q["X"] for q in by_slot[slot]].index(r["X"])
        return [pool[(idx + j) % len(pool)] for j in range(min(N_PARTNERS, len(pool)))]

    gen = torch.Generator().manual_seed(1234)

    # ---------- pass 2: interventions (records are appended as they finish) ----------
    os.makedirs(args.out, exist_ok=True)
    partial = open(os.path.join(args.out, f"{args.model}.jsonl"), "w")
    for i, r in enumerate(recs):
        p, cpos, lg0 = clean[(r["item"], r["arm"], r["X"])]
        lp0 = torch.log_softmax(lg0, -1)
        a = ans_tok(p.answer)
        tx = ans_tok(p.X)
        r["swaps"] = []
        for q in partners(r):
            ty = ans_tok(q["X"])
            ay = ans_tok(q["answer"])
            entry = {"partner": q["X"], "partner_answer": q["answer"]}
            for pos_name, pos in (("cue", cpos), ("final", [r["n_tokens"] - 1])):
                for m in kinds + ["logit", "random", "answer"]:
                    if m == "answer" and r["arm"] not in CONTRAST_ARMS:
                        continue
                    if m == "answer" and a == tx:  # answer is X itself (R arms): same as the X-swap
                        continue
                    edits = {}
                    for l in swap_layers:
                        if m == "answer":
                            A2 = core.lens_vectors(S, l, [a, ay], "jlens")
                        elif m == "random":
                            ref = core.lens_vectors(S, l, [tx, ty], "jlens")
                            A2 = torch.randn(2, ref.shape[1], generator=gen).to(ref.device)
                            A2 = A2 / A2.norm(dim=1, keepdim=True) * ref.norm(dim=1, keepdim=True)
                        else:
                            A2 = core.lens_vectors(S, l, [tx, ty], None if m == "logit" else m)
                        edits[l] = core.swap_fn(A2, pos)
                    lg, _, _ = core.run(S, p.text, edits=edits)
                    lp = torch.log_softmax(lg, -1)
                    e = {"drop": float(lp0[a] - lp[a]), "top1_changed": int(lg.argmax()) != int(lg0.argmax())}
                    if r["arm"] in CONTRAST_ARMS and ay != a:
                        e["shift"] = float((lg[ay] - lg[a]) - (lg0[ay] - lg0[a]))
                        e["flip"] = int(lg.argmax()) == ay
                    entry[f"{pos_name}:{m}"] = e
            # exploratory: final-token counterfactual patch with / without J-clamp
            qp, _, _ = clean[(q["item"], q["arm"], q["X"])]
            _, recq, _ = core.run(S, qp.text, record=swap_layers)
            _, recx, _ = core.run(S, p.text, record=swap_layers)
            for clamp in (False, True):
                edits = {}
                for l in swap_layers:
                    hy, hx = recq[l][-1], recx[l][-1]
                    if clamp:
                        toks = set()
                        for h in (hx, hy):
                            toks |= set(core.lens_logits(S, h, l, "jlens").topk(10).indices.tolist())
                        toks |= {tx, ty}
                        V = core.lens_vectors(S, l, sorted(toks), "jlens")
                        Q, _ = torch.linalg.qr(V.T)
                        new = hy + Q @ (Q.T @ (hx - hy))
                    else:
                        new = hy

                    def fn(h, new=new):
                        h2 = h.clone()
                        h2[0, -1] = new.to(h.dtype)
                        return h2

                    edits[l] = fn
                lg, _, _ = core.run(S, p.text, edits=edits)
                lp = torch.log_softmax(lg, -1)
                entry["final_patch" + (":clamped" if clamp else "")] = {"drop": float(lp0[a] - lp[a])}
            r["swaps"].append(entry)

        # ablation
        spare = core.clean_topk_all_positions(S, p.text, 10)
        r["ablation"] = {}
        for mode, seeds in (("topk", [0]), ("random_tokens_matched", list(range(N_ABL_SEEDS)))):
            drops, fr = [], []
            for sd in seeds:
                st = core.AblationStats()
                edits = {l: core.ablate_topk_fn(S, l, "jlens", 10, spare, mode=mode, seed=sd + 7 * i, stats=st)
                         for l in abl_layers}
                lg, _, _ = core.run(S, p.text, edits=edits)
                drops.append(float(lp0[a] - torch.log_softmax(lg, -1)[a]))
                fr.append(st.frac_removed)
            r["ablation"][mode] = {"drops": drops, "frac_removed": fr}
        partial.write(json.dumps(r) + "\n")
        partial.flush()
        if i % 25 == 0:
            s0 = r["swaps"][0] if r["swaps"] else {}
            log(f"interv {i}/{len(recs)} {r['family']} {r['arm']} {r['X']}: "
                f"cue:jlens drop={s0.get('cue:jlens', {}).get('drop', float('nan')):.2f} "
                f"abl={r['ablation']['topk']['drops'][0]:.2f} vs {sum(r['ablation']['random_tokens_matched']['drops'])/N_ABL_SEEDS:.2f}")

    # ---------- neutral prompts: per-token false-positive base rates ----------
    neutral = {f: {x: [0] * (L - 1) for x in vocab[f]} for f in vocab}
    npos = 0
    for s in NEUTRAL:
        _, rec, ids = core.run(S, s, record=range(L - 1))
        npos += ids.shape[0] - 1
        for l in range(L - 1):
            lgs = core.lens_logits(S, rec[l][1:], l, "jlens")  # skip first position
            for f in vocab:
                for x in vocab[f]:
                    best = lgs[:, variants[x]].max(-1).values  # [pos]
                    rank = (lgs > best[:, None]).sum(-1) + 1
                    neutral[f][x][l] += int((rank <= 10).sum())
    neutral = {f: {x: [c / npos for c in v] for x, v in d.items()} for f, d in neutral.items()}

    partial.close()
    json.dump({"model": args.model, "swap_layers": swap_layers, "ablate_layers": abl_layers,
               "neutral_hit10_rate_per_position": neutral, "n_neutral_positions": npos},
              open(os.path.join(args.out, f"{args.model}_neutral.json"), "w"))
    log("done", len(recs), "prompts")


if __name__ == "__main__":
    main()
