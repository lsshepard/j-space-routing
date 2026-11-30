"""Phase 1b runner: a more sensitive swap measure on the Phase 1 stimuli.
Implements docs/phase1b_preregistration.md.

For every prompt and swap partner, at the cue tokens:
  * the J-lens X-swap at each single layer of the pre-registered swap band,
  * the same X-swap at all band layers at once (the Phase 1 measure),
  * a random-direction swap at each single layer (norm-matched),
  * an answer-swap at each single layer (T arms where the answer is not X).
Each condition records the shift of the logit difference towards the partner's
answer, the drop in the clean answer's log-prob, and whether the top-1 flips
to the partner's answer. The shift is recorded for every arm, including N and A.

Records are appended to <out>/<model>.jsonl as soon as each prompt finishes.

Usage: python -m jspace.run_p1b --model llama3.1-8b-it --out results/p1b
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from jspace import core
from jspace.p1_data import all_prompts
from jspace.run_p1 import BANDS, N_PARTNERS, cue_positions

CONTRAST_ARMS = {"R", "T", "T_latent", "T_instr", "T_letter"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="results/p1b")
    ap.add_argument("--limit", type=int, default=None, help="debug: prompts per (family, arm)")
    args = ap.parse_args()

    S = core.load(args.model, lens_kinds=["jlens"])
    tok = S.tok
    lo, hi = BANDS[args.model]["swap"]
    layers = list(range(lo, hi + 1))
    log("loaded", S.hf_id, "swap layers", layers)

    prompts = all_prompts()
    prompts = [p for p in prompts if p.family in ("F1", "F2")]
    if args.limit:
        keep, cnt = [], {}
        for p in prompts:
            k = (p.family, p.arm)
            if cnt.get(k, 0) < args.limit:
                keep.append(p)
                cnt[k] = cnt.get(k, 0) + 1
        prompts = keep

    def at(w):
        return core.answer_token(tok, w)

    # ---------- clean pass ----------
    recs, clean = [], {}
    for i, p in enumerate(prompts):
        cpos = cue_positions(S, p)
        lg, _, ids = core.run(S, p.text)
        lg = lg.float()
        lp = torch.log_softmax(lg, -1)
        a = at(p.answer)
        others = lg.clone()
        others[a] = -float("inf")
        r = {"family": p.family, "item": p.item, "arm": p.arm, "X": p.X, "answer": p.answer,
             "meta": p.meta, "n_tokens": int(ids.shape[0]), "cue_positions": cpos,
             "clean_lp": float(lp[a]), "clean_margin": float(lg[a] - others.max()),
             "correct": int(lg.argmax()) == a}
        recs.append(r)
        clean[(p.item, p.arm, p.X)] = (p, cpos, lg)
        if i % 100 == 0:
            log(f"clean {i}/{len(prompts)}")

    # ---------- partners (identical rule to Phase 1) ----------
    def slot(r):
        return (r["family"], r["arm"]) if r["family"] == "F2" else (r["family"], r["arm"], r["meta"]["sentence"])

    by_slot = {}
    for r in recs:
        by_slot.setdefault(slot(r), []).append(r)

    def partners(r):
        pool = [q for q in by_slot[slot(r)] if q["X"] != r["X"] and at(q["answer"]) != at(r["answer"])
                and at(q["X"]) != at(r["X"])
                and (r["family"] != "F2" or q["meta"]["lang"] != r["meta"]["lang"])]
        if not pool:
            return []
        idx = [q["X"] for q in by_slot[slot(r)]].index(r["X"])
        return [pool[(idx + j) % len(pool)] for j in range(min(N_PARTNERS, len(pool)))]

    gen = torch.Generator().manual_seed(4321)

    # ---------- swaps ----------
    os.makedirs(args.out, exist_ok=True)
    fout = open(os.path.join(args.out, f"{args.model}.jsonl"), "w")
    t0 = time.time()
    for i, r in enumerate(recs):
        p, cpos, lg0 = clean[(r["item"], r["arm"], r["X"])]
        lp0 = torch.log_softmax(lg0, -1)
        a, tx = at(p.answer), at(p.X)
        r["swaps"] = []
        for q in partners(r):
            ty, ay = at(q["X"]), at(q["answer"])

            def score(edits):
                lg, _, _ = core.run(S, p.text, edits=edits)
                lg = lg.float()
                lp = torch.log_softmax(lg, -1)
                return {"shift": float((lg[ay] - lg[a]) - (lg0[ay] - lg0[a])),
                        "drop": float(lp0[a] - lp[a]),
                        "flip": int(lg.argmax()) == ay}

            vx = {l: core.lens_vectors(S, l, [tx, ty], "jlens") for l in layers}
            e = {"partner": q["X"], "partner_answer": q["answer"], "layers": layers,
                 "jlens": [], "random": [], "answer": []}
            for l in layers:
                e["jlens"].append(score({l: core.swap_fn(vx[l], cpos)}))
                R2 = torch.randn(2, vx[l].shape[1], generator=gen).to(vx[l].device)
                R2 = R2 / R2.norm(dim=1, keepdim=True) * vx[l].norm(dim=1, keepdim=True)
                e["random"].append(score({l: core.swap_fn(R2, cpos)}))
                if r["arm"] in CONTRAST_ARMS and a != tx:
                    va = core.lens_vectors(S, l, [a, ay], "jlens")
                    e["answer"].append(score({l: core.swap_fn(va, cpos)}))
            e["jlens_band"] = score({l: core.swap_fn(vx[l], cpos) for l in layers})
            r["swaps"].append(e)
        fout.write(json.dumps(r) + "\n")
        fout.flush()
        if i % 25 == 0:
            s = r["swaps"][0]["jlens"] if r["swaps"] else []
            m = sum(x["shift"] for x in s) / len(s) if s else float("nan")
            log(f"swap {i}/{len(recs)} {r['family']} {r['arm']} {r['X']}: mean jlens shift={m:.2f} "
                f"({time.time() - t0:.0f}s)")
    fout.close()
    log("done", len(recs), "prompts")


if __name__ == "__main__":
    main()
