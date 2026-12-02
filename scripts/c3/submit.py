"""Submit one c3 job running a slice of the P4 sweep (legacy storage, inline files).

    python scripts/c3/submit.py --configs "capital_lens_lam1 capital_lens_lam0" --seeds "0 1" \
        --hours 8 [--hardware l40 --provider nextgen] [--dry-run]

Reads C3_API_KEY from ~/.c3/cs2881.env. Sends no HF token (Qwen is ungated).
"""
import argparse, json, os, pathlib, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--configs", default="")
ap.add_argument("--seeds", default="0 1 2")
ap.add_argument("--model", default="qwen3.5-4b")
ap.add_argument("--branch", default="p3-p4")
ap.add_argument("--hours", type=float, default=8)
ap.add_argument("--hardware", default="l40")
ap.add_argument("--provider", default="nextgen")
ap.add_argument("--name", default="p4")
ap.add_argument("--exp", default="p4", help="experiments/<exp>")
ap.add_argument("--transfer", default="arithmetic passage_language sentiment")
ap.add_argument("--complex", action="store_true", help="also run the complex-task battery")
ap.add_argument("--job-script", default="", help="run this repo script instead of the sweep")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

here = pathlib.Path(__file__).parent
wall = int(a.hours * 3600)
env = (f'CONFIGS="{a.configs}"\nSEEDS="{a.seeds}"\nMODEL="{a.model}"\nBRANCH="{a.branch}"\n'
       f'WALL_S={wall}\nEXP="{a.exp}"\nTRANSFER="{a.transfer}"\nCOMPLEX={int(a.complex)}\nJOB_SCRIPT="{a.job_script}"\n')
hh, mm = divmod(wall // 60, 60)
c3 = (f"project: jsr-p4\nname: {a.name}\nscript: run.sh\nhardware: {a.hardware}\n"
      f'time: "{hh:02d}:{mm:02d}:00"\ndocker:\n  image: pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime\n'
      "  requires_accelerator: cuda\n")
args = {"storage": "legacy", "project": "jsr-p4", "hardware": a.hardware, "provider": a.provider,
        "walltime_seconds": wall, "capacity": {"on_unavailable": "wait", "max_wait_minutes": 120},
        "script": "run.sh",
        "files": [{"path": "run.sh", "content": (here / "run.sh").read_text(), "executable": True},
                  {"path": "job.env", "content": env}, {"path": ".c3", "content": c3}]}
if a.dry_run:
    print(json.dumps({**args, "files": [f["path"] for f in args["files"]]}, indent=1))
    raise SystemExit
key = [l.split("=", 1)[1].strip() for l in open(os.path.expanduser("~/.c3/cs2881.env"))
       if "C3_API_KEY" in l][0]
body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                   "params": {"name": "deploy", "arguments": args}})
out = subprocess.run(["curl", "-sS", "-m", "120", "-X", "POST", "https://api.cthree.cloud/mcp",
                      "-H", f"Authorization: Bearer {key}", "-H", "Content-Type: application/json",
                      "-H", "Accept: application/json, text/event-stream", "--data-binary", "@-"],
                     input=body, capture_output=True, text=True).stdout
r = json.loads(out).get("result", {})
txt = r["content"][0]["text"] if "content" in r else out
try:
    j = json.loads(txt); print(json.dumps({k: j.get(k) for k in ("job_id", "status", "provider", "hardware_profile", "error")}))
except Exception:
    print(txt[:1500])
