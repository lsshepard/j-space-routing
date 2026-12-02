"""Capability of the base model and adapters: MMLU subset + GSM8K (CoT and direct) + multi-step arithmetic.

    python -m jsr.capability_eval --out runs/p4e/capability --adapter ce_all runs/p4e/ce_all/ckpt-500
"""

from __future__ import annotations

import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--adapter", nargs=2, action="append", default=[], metavar=("NAME", "PATH"))
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--mmlu", type=int, default=200)
    ap.add_argument("--n-gsm", type=int, default=60)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device")
    a = ap.parse_args()
    from peft import PeftModel

    from jsr.capability import mmlu_accuracy, mmlu_items
    from jsr.complex_tasks import battery, evaluate_battery
    from jsr.models import load_model

    base, tok, spec = load_model(a.model, device=a.device)
    mm = mmlu_items(a.mmlu)
    bat = {k: v for k, v in battery(n_arith=40, n_hop=1, n_gsm=a.n_gsm, depths=(2, 3)).items()
           if k.startswith(("arith", "gsm8k"))}
    os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/capability.jsonl"
    done = {json.loads(l)["model"] for l in open(path)} if os.path.exists(path) else set()
    for name, adapter in ([] if a.no_base else [("base", None)]) + [tuple(x) for x in a.adapter]:
        if name in done:
            continue
        model = base if adapter is None else PeftModel.from_pretrained(base, adapter)
        model.eval()
        rec = {"model": name, "mmlu": mmlu_accuracy(model, tok, spec, mm)}
        rec["battery"], _ = evaluate_battery(model, tok, spec, bat, batch_size=32)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(name, json.dumps(rec), flush=True)
        if adapter is not None:
            base = model.unload()


if __name__ == "__main__":
    main()
