"""Print capability-battery generations of an adapter (diagnose generation failures).
    python scripts/diag_battery.py runs/sum_team/bound_s0/adapter"""
import json
import sys

from peft import PeftModel

from jsr.complex_tasks import battery, evaluate_battery
from jsr.models import MODELS, load_model

base, tok, spec = load_model("llama3.1-8b-it", device="cuda")
for ad in sys.argv[1:] or [None]:
    m = base if ad is None else PeftModel.from_pretrained(base, ad)
    acc, gens = evaluate_battery(m, tok, MODELS["llama3.1-8b-it"], battery(n_gsm=4))
    print(json.dumps({"adapter": ad, "acc": acc, "samples": {k: v[:3] for k, v in gens.items()}}), flush=True)
    if ad is not None:
        base = m.unload()
