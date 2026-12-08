"""The 8-dim J-lens capital subspace per layer (same construction as train.py's slot_Q), for runs trained without
slot_subspace, so jsr.slot_ablate can test them.   python scripts/make_slot_Q.py RUN_DIR OUT.pt L1 L2 ... [--k 8]"""
import json, sys, torch
from jsr.models import load_model
from jsr.tasks import get_family, make_split
from jsr.readout import primary_variant
from jsr.lens_geometry import lens_directions, top_subspace, unembed_basis
from jsr.train import _penalty_lens
args = sys.argv[1:]; k = 8
if "--k" in args: i = args.index("--k"); k = int(args[i + 1]); del args[i:i + 2]
run, out, layers = args[0], args[1], [int(x) for x in args[2:]]
cfg = json.load(open(f"{run}/config.json"))
fam = get_family(cfg["family"]); sp = make_split(fam, seed=cfg["split_seed"], n_fixed=cfg.get("n_fixed"))
model, tok, spec = load_model(cfg["model"])
ents = list(sp.train_entities) + list(sp.test_entities)
words = sorted({it.intermediate for it in fam.items("transform", ents)})
W, g = unembed_basis(model)
U = (W[[primary_variant(tok, w)[0] for w in words]] * g).float()
D = lens_directions(_penalty_lens(cfg["model"], "jlens", layers), layers, U)
torch.save({l: top_subspace(D[l], k).cpu() for l in layers}, out)
print("saved", out, len(words), "words", layers)
