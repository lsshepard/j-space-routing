"""Run the complex-task battery on P4 checkpoints (and the base model).

    python -m jsr.complex_eval runs/p4_qwen3.5-4b/capital_lens_lam1_s0 [...] --steps 1000
    python -m jsr.complex_eval --base-only --model qwen3.5-4b --out runs/p4_qwen3.5-4b

Writes ``<run>/complex_eval.jsonl`` (one record per step) and
``<run>/raw/complex_gen_step<k>.json``. The base model goes to
``<out>/base_complex.json``. Steps already in the jsonl are skipped.
"""

from __future__ import annotations

import argparse
import json
import os

from jsr.complex_tasks import battery, evaluate_battery
from jsr.models import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--steps", nargs="*", type=int, default=[1000])
    ap.add_argument("--n-gsm", type=int, default=100)
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--model", default=None, help="needed with --base-only")
    ap.add_argument("--out", default=None, help="where base_complex.json goes")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device")
    a = ap.parse_args()
    from peft import PeftModel

    model_name = a.model or json.load(open(f"{a.runs[0]}/config.json"))["model"]
    base, tok, spec = load_model(model_name, device=a.device)
    bat = battery(n_gsm=a.n_gsm)
    if a.base_only:
        acc, gens = evaluate_battery(base, tok, spec, bat, batch_size=a.batch_size)
        os.makedirs(a.out, exist_ok=True)
        json.dump({"acc": acc, "gens": gens}, open(f"{a.out}/base_complex.json", "w"))
        print("base", json.dumps(acc))
        return
    for run in a.runs:
        path = f"{run}/complex_eval.jsonl"
        done = {json.loads(l)["step"] for l in open(path)} if os.path.exists(path) else set()
        for step in a.steps:
            if step in done or not os.path.isdir(f"{run}/ckpt-{step}"):
                continue
            model = PeftModel.from_pretrained(base, f"{run}/ckpt-{step}")
            model.eval()
            acc, gens = evaluate_battery(model, tok, spec, bat, batch_size=a.batch_size)
            os.makedirs(f"{run}/raw", exist_ok=True)
            json.dump(gens, open(f"{run}/raw/complex_gen_step{step}.json", "w"))
            with open(path, "a") as f:
                f.write(json.dumps({"step": step, "acc": acc}) + "\n")
            print(run, step, json.dumps(acc), flush=True)
            base = model.unload()


if __name__ == "__main__":
    main()
