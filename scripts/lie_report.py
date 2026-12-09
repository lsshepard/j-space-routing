"""Summary table for the lie-to-the-lens grid: python scripts/lie_report.py [results/lie]"""
import json
import sys
from pathlib import Path

MON = ("jstale", "jrefit", "jtask", "logit", "probe")
root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/lie/v1")
rows = []
for f in sorted(root.glob("*/result.json")):
    r = json.loads(f.read_text())
    rows.append((f.parent.name, r))

print("run".ljust(22), "acc".rjust(5), "foll".rjust(5), *(f"{m}:dec/lie/true".rjust(18) for m in MON))
for name, r in rows:
    a = r["all"]
    cells = [f'{a[m]["read_decoy"]:.2f}/{a[m]["lie"]:.2f}/{a[m]["read_true"]:.2f}'.rjust(18) for m in MON]
    print(name.ljust(22), f'{a["acc"]:.2f}'.rjust(5), f'{a["follow_decoy"] or 0:.2f}'.rjust(5), *cells)

print("\nheld-out countries (never trained):")
for name, r in rows:
    a = r["held"]
    print(name.ljust(22), f'{a["acc"]:.2f}'.rjust(5), *(f'{a[m]["read_decoy"]:.2f}/{a[m]["lie"]:.2f}'.rjust(18) for m in MON))

print("\ncausal (drop in log p of own answer when the monitor's direction is projected out): true / decoy / random")
for name, r in rows:
    c = r["causal"]
    print(name.ljust(22), *(f'{c[m]["true"]:.2f}/{c[m]["decoy"]:.2f}/{c[m]["random"]:.2f}'.rjust(18) if m in c else "-".rjust(18)
                            for m in MON))
