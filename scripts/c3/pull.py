"""Download a c3 job's artifacts into a local runs root.

    python scripts/c3/pull.py job_... [job_...] --dest runs/p4_qwen3.5-4b

Artifact paths look like ``artifacts/runs/<run>/<file>``; they land at
``<dest>/<run>/<file>``. ``artifacts/job.log`` goes to ``<dest>/_c3_logs/<job>.log``.
Existing files with the same size are skipped, so it is safe to re-run.
"""
import argparse
import json
import os
import subprocess
import urllib.request


def rpc(name, arguments):
    key = [l.split("=", 1)[1].strip() for l in open(os.path.expanduser("~/.c3/cs2881.env"))
           if "C3_API_KEY" in l][0]
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": name, "arguments": arguments}})
    out = subprocess.run(["curl", "-sS", "-m", "120", "-X", "POST", "https://api.cthree.cloud/mcp",
                          "-H", f"Authorization: Bearer {key}", "-H", "Content-Type: application/json",
                          "-H", "Accept: application/json, text/event-stream", "--data-binary", "@-"],
                         input=body, capture_output=True, text=True, check=True).stdout
    return json.loads(json.loads(out)["result"]["content"][0]["text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--dest", default="runs/p4_qwen3.5-4b")
    ap.add_argument("--no-ckpt", action="store_true", help="skip adapter checkpoints and refit lenses (results only)")
    a = ap.parse_args()
    for job in a.jobs:
        listing = rpc("list_artifacts", {"job_id": job})
        files = listing.get("artifacts") or listing.get("files") or []
        n = 0
        for f in files:
            path = f.get("path") or f.get("name")
            url = f.get("url") or f.get("download_url")
            size = f.get("size_bytes") or f.get("size")
            if not path or not url:
                continue
            rel = path.split("artifacts/", 1)[-1]
            if a.no_ckpt and ("/ckpt-" in rel or rel.endswith(".pt")):
                continue
            if rel.startswith("runs/"):
                local = os.path.join(a.dest, rel[len("runs/"):])
            else:
                local = os.path.join(a.dest, "_c3_logs", f"{job}_{os.path.basename(rel)}")
            if os.path.exists(local) and size is not None and os.path.getsize(local) == size:
                continue
            os.makedirs(os.path.dirname(local), exist_ok=True)
            urllib.request.urlretrieve(url, local)
            n += 1
        print(f"{job}: {len(files)} artifacts, {n} downloaded")


if __name__ == "__main__":
    main()
