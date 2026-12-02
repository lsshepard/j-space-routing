"""Submit queued c3 jobs, keeping at most MAX of ours running and only when
the balance covers the job's walltime. Prints each submission."""
import json, subprocess, sys, time
sys.path.insert(0, "scripts/c3")
from pull import rpc

MAX = int(__import__('os').environ.get('C3_MAX', 3))
GBP_PER_H = 0.95
RESERVE = float(__import__("os").environ.get("C3_RESERVE", 0))  # GBP kept for jobs already running
running = sys.argv[1].split(",")  # our jobs already running
queue = [  # (hours, submit args)
    (6, ["--job-script", "scripts/shared_dir_job.sh", "--name", "shared_dir"]),
    (8, ["--exp", "p4c", "--configs", "capital_multi_all capital_jpp_all", "--seeds", "0 1",
         "--complex", "--transfer", "passage_language sentiment", "--name", "p4c_capital"]),
    (10, ["--job-script", "scripts/iter_refit_job.sh", "--name", "iter_refit"]),
    (8, ["--exp", "p4c", "--configs", "antonym_multi_all antonym_jpp_all", "--seeds", "0 1",
         "--complex", "--transfer", "passage_language sentiment", "--name", "p4c_antonym"]),
    (6, ["--job-script", "scripts/secret_job.sh", "--name", "p4d_secret"]),
    # reruns after the 3-lens OOM fix / the credit-saving cancel
    (7, ["--exp", "p4c", "--configs", "capital_multi_all antonym_multi_all", "--seeds", "0",
         "--complex", "--transfer", "passage_language sentiment", "--name", "p4c_multi"]),
    (6, ["--exp", "p4c", "--configs", "antonym_jpp_all", "--seeds", "0 1",
         "--complex", "--transfer", "passage_language sentiment", "--name", "p4c_antonym_jpp"]),
]
warned = False
skip = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set()
queue = [q for q in queue if q[1][-1] not in skip]
while queue:
    live = []
    for j in running:
        try:
            s = rpc("get_job", {"job_id": j})["status"]
        except Exception:
            s = "RUNNING"
        if s in ("RUNNING", "QUEUED", "PENDING", "STARTING"):
            live.append(j)
        else:
            print(f"[queue] {j} ended: {s}", flush=True)
    running = live
    if len(running) < MAX:
        hours, args = queue[0]
        bal = rpc("balance", {})["balance_gbp"]
        need = hours * GBP_PER_H * 0.8 + 1 + RESERVE  # jobs stop early; 80% of walltime
        if bal < need:
            if not warned:
                print(f"[queue] waiting for credit: balance £{bal:.2f} < £{need:.2f} for {args[-1]}", flush=True)
                warned = True
        else:
            out = subprocess.run([".venv/bin/python", "scripts/c3/submit.py", "--hours", str(hours), *args],
                                 capture_output=True, text=True).stdout
            print(f"[queue] submit {args[-1]}: {out.strip()}", flush=True)
            try:
                jid = json.loads(out.strip().splitlines()[-1]).get("job_id")
            except Exception:
                jid = None
            if jid:
                running.append(jid)
                queue.pop(0)
                warned = False
                with open("runs/p4_jobs.json") as f:
                    d = json.load(f)
                d.setdefault("p4c", {})[jid] = " ".join(args)
                json.dump(d, open("runs/p4_jobs.json", "w"), indent=1)
    time.sleep(300)
print("[queue] all submitted", flush=True)
