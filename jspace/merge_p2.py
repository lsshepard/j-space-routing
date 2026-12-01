"""Merge the family-sharded Phase 2 main run into one file per model.

The main run is split across pods by family (docs/phase2_preregistration.md §9). Partners,
readout vocabularies and neutral base rates are all within-family, so concatenating the
shards gives the same records as one unsharded run, apart from the random-control draws.

Usage: python -m jspace.merge_p2 --model llama3.1-8b-it --out results/p2 SHARD.jsonl [SHARD.jsonl ...]
Each SHARD.jsonl needs its SHARD_neutral.json next to it. Writes <out>/<model>.jsonl and
<out>/<model>_neutral.json.
"""

from __future__ import annotations

import argparse
import json
import os

from jspace.p2_data import FAMILIES, all_prompts

SAME_KEYS = ("model", "swap_layers", "ablate_layers", "lens_kinds", "abl_draws", "n_neutral_positions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="results/p2")
    ap.add_argument("shards", nargs="+")
    args = ap.parse_args()

    recs, neutral, base = [], {}, None
    for path in args.shards:
        rs = [json.loads(l) for l in open(path)]
        nj = json.load(open(path.replace(".jsonl", "_neutral.json")))
        if base is None:
            base = nj
        for k in SAME_KEYS:
            assert nj[k] == base[k], f"{path}: {k} differs from the first shard"
        assert nj["model"] == args.model, f"{path} is {nj['model']}, not {args.model}"
        fams = {r["family"] for r in rs}
        assert not fams & {r["family"] for r in recs}, f"{path}: family in more than one shard"
        for f in fams:
            neutral[f] = nj["neutral_hit10_rate_per_position"][f]
        recs += rs
        print(f"{path}: {len(rs)} records, families {sorted(fams)}")

    expect = {}
    for p in all_prompts(args.model):
        expect[p.family] = expect.get(p.family, 0) + 1
    got = {}
    for r in recs:
        got[r["family"]] = got.get(r["family"], 0) + 1
    assert got == expect, f"record counts {got} != expected {expect}"

    recs.sort(key=lambda r: FAMILIES.index(r["family"]))  # stable: keeps within-family order
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{args.model}.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump({**base, "neutral_hit10_rate_per_position": {f: neutral[f] for f in FAMILIES if f in neutral},
               "shards": [os.path.basename(p) for p in args.shards]},
              open(os.path.join(args.out, f"{args.model}_neutral.json"), "w"))
    print(f"wrote {len(recs)} records for {args.model} to {args.out}")


if __name__ == "__main__":
    main()
