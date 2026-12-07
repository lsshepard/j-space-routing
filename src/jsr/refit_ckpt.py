"""Standalone J-lens refit on one checkpoint (P4u). Loads a single model copy (p4_eval --refit held two and
ran out of memory on the 4B free-slot model), fits on deep layers only, few short prompts.

    python -m jsr.refit_ckpt runs/p4u/z_s0/ckpt-1000 --prompts 48 --seq 96 --dim-batch 32
"""

from __future__ import annotations

import argparse
import json
import time

import torch


def main():
    from peft import PeftModel

    from jsr import refit as rf
    from jsr.models import Handles, load_model
    from jsr.readout import resolve_layers

    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--model", default=None)
    ap.add_argument("--prompts", type=int, default=48)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--dim-batch", type=int, default=32)
    ap.add_argument("--out", default=None)
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="fit only these layers (default: deep)")
    a = ap.parse_args()
    name = a.model or json.load(open(f"{a.ckpt}/../config.json"))["model"]
    model, tok, _ = load_model(name)
    layers = a.layers or resolve_layers("deep", Handles(model).n_layers)
    model = PeftModel.from_pretrained(model, a.ckpt)
    t0 = time.time()
    db = a.dim_batch
    while True:
        try:
            lens = rf.refit(model, tok, rf.fit_prompts(a.prompts), source_layers=layers, dim_batch=db,
                            max_seq_len=a.seq)
            break
        except torch.OutOfMemoryError:
            if db <= 8:
                raise
            db //= 2
            print(f"[refit] OOM, dim_batch -> {db}", flush=True)
            torch.cuda.empty_cache()
            model, tok, _ = load_model(name)
            model = PeftModel.from_pretrained(model, a.ckpt)
    out = a.out or f"{a.ckpt}/refit_lens.pt"
    lens.save(out)
    print(f"[refit] {out} layers={layers} dim_batch={db} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
