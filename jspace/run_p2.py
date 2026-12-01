"""Phase 2 runner (main study, 9 families). Implements docs/phase2_preregistration.md.

Two stages:

--stage behaviour  clean pass only (correctness, clean log-prob and margin).
                   Used before the freeze to apply the T-arm inclusion rule.
--stage main       for every prompt:
  * readout of X per layer (J-lens, J++, R-lens, logit lens) at the cue and the
    final token, with same-family false positives (as in Phase 1);
  * at the cue tokens, at each single layer of the pre-registered swap band:
    the X-swap with J-lens, J++ and R-lens vectors, a norm-matched random swap,
    and an answer-swap (R and T arms, when the answer token is not X's);
  * the J-lens X-swap at all band layers at once (the Phase 1 measure);
  * exploratory: final-token counterfactual patch, with and without a J-clamp;
  * ablation: top-10 J-space directions vs the norm-matched
    random_tokens_matched control (--abl-draws draws) over the ablation band.
Each swap records the logit-difference shift towards the partner's answer
(primary), the drop in the clean answer's log-prob, and the top-1 flip.

Records are appended to <out>/<model>.jsonl as soon as each prompt finishes.
Neutral-prompt false-positive base rates go to <out>/<model>_neutral.json.

Usage:
  python -m jspace.run_p2 --model llama3.1-8b-it --stage behaviour --limit 30 --out results/p2/behaviour
  python -m jspace.run_p2 --model llama3.1-8b-it --stage main --out results/p2
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from jspace import core
from jspace.p2_data import NEUTRAL, all_prompts, answer_id, assign_partners, x_token
from jspace.run_p1 import BANDS, N_PARTNERS, cue_positions, rank_rows

LENS_KINDS = ("jlens", "jpp", "rlens")
N_ABL_DRAWS = 8  # PLAN.md suggests 20-100; cut to 8 for runtime (pre-registration, Deviations)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def variants(tok, word):
    """Readout token variants of ``word``, without whitespace-only tokens (Llama
    encodes " 7" as " " + "7")."""
    return [i for i in core.first_token_variants(tok, word) if tok.decode([i]).strip()]


def answer_swap_arm(arm):
    return arm == "R" or arm.startswith("T")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", choices=["behaviour", "main"], required=True)
    ap.add_argument("--out", default="results/p2")
    ap.add_argument("--limit", type=int, default=None, help="prompts per (family, arm)")
    ap.add_argument("--families", default=None, help="comma-separated families, overriding the per-model default; the main run is "
                    "sharded by family this way (docs/phase2_preregistration.md §9)")
    ap.add_argument("--abl-draws", type=int, default=N_ABL_DRAWS)
    args = ap.parse_args()
    main_stage = args.stage == "main"

    kinds = [k for k in LENS_KINDS if k in core.MODELS[args.model][1]] if main_stage else ["jlens"]
    S = core.load(args.model, lens_kinds=kinds)
    tok, L = S.tok, S.n_layers
    sw_lo, sw_hi = BANDS[args.model]["swap"]
    ab_lo, ab_hi = BANDS[args.model]["ablate"]
    swap_layers = list(range(sw_lo, sw_hi + 1))
    abl_layers = list(range(ab_lo, ab_hi + 1))
    log("loaded", S.hf_id, kinds, args.stage, "swap", swap_layers, "ablate", abl_layers)

    fams = args.families.split(",") if args.families else None
    prompts = all_prompts(args.model, fams)
    if args.limit:
        keep, cnt = [], {}
        for p in prompts:
            k = (p.family, p.arm)
            if cnt.get(k, 0) < args.limit:
                keep.append(p)
                cnt[k] = cnt.get(k, 0) + 1
        prompts = keep
    log(len(prompts), "prompts")

    def encode(s):
        return S.model.encode(s)[0].tolist()

    vocab = {}
    for p in prompts:
        vocab.setdefault(p.family, set()).add(p.X)
    var = {(f, x): variants(tok, x) for f in vocab for x in vocab[f]}
    readers = kinds + ["logit"]

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.model}.jsonl")

    # ---------- clean pass ----------
    recs, clean = [], []
    fout = None if main_stage else open(path, "w")
    for i, p in enumerate(prompts):
        cpos = cue_positions(S, p)
        a = answer_id(encode, tok, p)
        lg, rec, ids = core.run(S, p.text, record=range(L - 1) if main_stage else ())
        lg = lg.float()
        lp = torch.log_softmax(lg, -1)
        others = lg.clone()
        others[a] = -float("inf")
        r = {"family": p.family, "item": p.item, "arm": p.arm, "X": p.X, "answer": p.answer, "meta": p.meta,
             "n_tokens": int(ids.shape[0]), "cue_positions": cpos, "answer_id": a, "x_id": x_token(tok, p),
             "answer_token_str": tok.decode([a]), "x_token_str": tok.decode([x_token(tok, p)]),
             "clean_lp": float(lp[a]), "clean_margin": float(lg[a] - others.max()),
             "clean_top1": tok.decode([int(lg.argmax())]), "correct": int(lg.argmax()) == a}
        if main_stage:
            r["readout"] = {}
            others_x = [x for x in vocab[p.family] if x != p.X]
            for rd in readers:
                kind = None if rd == "logit" else rd
                out = {"cue_best_rank": [], "final_rank": [], "cue_fp10": [], "final_fp10": []}
                for l in range(L - 1):
                    lgc = core.lens_logits(S, rec[l][cpos], l, kind)  # [ncue, V]
                    lgf = core.lens_logits(S, rec[l][-1], l, kind)
                    out["cue_best_rank"].append(int(rank_rows(lgc, var[(p.family, p.X)]).min()))
                    out["final_rank"].append(int(rank_rows(lgf[None], var[(p.family, p.X)])[0]))
                    if others_x:
                        out["cue_fp10"].append(sum(int(rank_rows(lgc, var[(p.family, o)]).min()) <= 10
                                                   for o in others_x) / len(others_x))
                        out["final_fp10"].append(sum(int(rank_rows(lgf[None], var[(p.family, o)])[0]) <= 10
                                                     for o in others_x) / len(others_x))
                r["readout"][rd] = out
            clean.append((p, cpos, lg))
        else:
            fout.write(json.dumps(r) + "\n")
            fout.flush()
        recs.append(r)
        if i % 50 == 0:
            log(f"clean {i}/{len(prompts)} {p.family} {p.arm} {p.X}: correct={r['correct']} top1={r['clean_top1']!r}")
    if not main_stage:
        fout.close()
        log("done", len(recs), "prompts")
        return

    partners = assign_partners(recs, N_PARTNERS)
    gen = torch.Generator().manual_seed(2468)

    # ---------- interventions (records are appended as they finish) ----------
    fout = open(path, "w")
    t0 = time.time()
    for i, r in enumerate(recs):
        p, cpos, lg0 = clean[i]
        lp0 = torch.log_softmax(lg0, -1)
        a, tx = r["answer_id"], r["x_id"]

        def score(edits, ay):
            lg, _, _ = core.run(S, p.text, edits=edits)
            lg = lg.float()
            lp = torch.log_softmax(lg, -1)
            return {"shift": float((lg[ay] - lg[a]) - (lg0[ay] - lg0[a])),
                    "drop": float(lp0[a] - lp[a]),
                    "flip": int(lg.argmax()) == ay}

        r["swaps"] = []
        recx = core.run(S, p.text, record=swap_layers)[1] if partners[i] else None
        for j in partners[i]:
            q = recs[j]
            ty, ay = q["x_id"], q["answer_id"]
            e = {"partner": q["X"], "partner_item": q["item"], "partner_answer": q["answer"], "layers": swap_layers,
                 "random": [], "answer": []}
            for kind in kinds:
                e[kind] = []
            vj = {}
            for l in swap_layers:
                for kind in kinds:
                    v = core.lens_vectors(S, l, [tx, ty], kind)
                    if kind == "jlens":
                        vj[l] = v
                    e[kind].append(score({l: core.swap_fn(v, cpos)}, ay))
                R2 = torch.randn(2, vj[l].shape[1], generator=gen).to(vj[l].device)
                R2 = R2 / R2.norm(dim=1, keepdim=True) * vj[l].norm(dim=1, keepdim=True)
                e["random"].append(score({l: core.swap_fn(R2, cpos)}, ay))
                if answer_swap_arm(r["arm"]) and a != tx:
                    va = core.lens_vectors(S, l, [a, ay], "jlens")
                    e["answer"].append(score({l: core.swap_fn(va, cpos)}, ay))
            e["jlens_band"] = score({l: core.swap_fn(vj[l], cpos) for l in swap_layers}, ay)

            # exploratory: final-token counterfactual patch with / without J-clamp (as in Phase 1)
            qp = clean[j][0]
            _, recq, _ = core.run(S, qp.text, record=swap_layers)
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
                e["final_patch" + (":clamped" if clamp else "")] = score(edits, ay)
            r["swaps"].append(e)

        # ablation: top-10 J-space directions vs norm-matched random-token control
        spare = core.clean_topk_all_positions(S, p.text, 10)
        r["ablation"] = {}
        for mode, seeds in (("topk", [0]), ("random_tokens_matched", list(range(args.abl_draws)))):
            drops, mdrops, fr = [], [], []
            for sd in seeds:
                st = core.AblationStats()
                edits = {l: core.ablate_topk_fn(S, l, "jlens", 10, spare, mode=mode, seed=sd + 1000 * i, stats=st)
                         for l in abl_layers}
                lg, _, _ = core.run(S, p.text, edits=edits)
                lg = lg.float()
                oth = lg.clone()
                oth[a] = -float("inf")
                drops.append(float(lp0[a] - torch.log_softmax(lg, -1)[a]))
                mdrops.append(r["clean_margin"] - float(lg[a] - oth.max()))
                fr.append(st.frac_removed)
            r["ablation"][mode] = {"drops": drops, "margin_drops": mdrops, "frac_removed": fr}

        fout.write(json.dumps(r) + "\n")
        fout.flush()
        if i % 25 == 0:
            s = r["swaps"][0]["jlens"] if r["swaps"] else []
            m = sum(x["shift"] for x in s) / len(s) if s else float("nan")
            ctl = r["ablation"]["random_tokens_matched"]["drops"]
            log(f"interv {i}/{len(recs)} {r['family']} {r['arm']} {r['X']}: mean jlens shift={m:.2f} "
                f"abl={r['ablation']['topk']['drops'][0]:.2f} vs {sum(ctl) / len(ctl):.2f} ({time.time() - t0:.0f}s)")
    fout.close()

    # ---------- neutral prompts: per-token false-positive base rates (as in Phase 1) ----------
    neutral = {f: {x: [0] * (L - 1) for x in vocab[f]} for f in vocab}
    npos = 0
    for s in NEUTRAL:
        _, rec, ids = core.run(S, s, record=range(L - 1))
        npos += ids.shape[0] - 1
        for l in range(L - 1):
            lgs = core.lens_logits(S, rec[l][1:], l, "jlens")  # skip first position
            for f in vocab:
                for x in vocab[f]:
                    best = lgs[:, var[(f, x)]].max(-1).values
                    rank = (lgs > best[:, None]).sum(-1) + 1
                    neutral[f][x][l] += int((rank <= 10).sum())
    neutral = {f: {x: [c / npos for c in v] for x, v in d.items()} for f, d in neutral.items()}
    json.dump({"model": args.model, "swap_layers": swap_layers, "ablate_layers": abl_layers, "lens_kinds": kinds,
               "abl_draws": args.abl_draws, "neutral_hit10_rate_per_position": neutral, "n_neutral_positions": npos},
              open(os.path.join(args.out, f"{args.model}_neutral.json"), "w"))
    log("done", len(recs), "prompts")


if __name__ == "__main__":
    main()
