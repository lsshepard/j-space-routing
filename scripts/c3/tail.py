"""Print the last lines of a c3 job's log: python scripts/c3/tail.py <job_id> [n]"""
import sys

sys.path.insert(0, "scripts/c3")
from pull import rpc

job = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 15
lines, cursor = [], None
for _ in range(200):
    args = {"job_id": job}
    if cursor:
        args["cursor"] = cursor
    r = rpc("job_logs", args)
    lines += [e.get("line", e) if isinstance(e, dict) else e for e in r.get("entries", [])]
    cursor = r.get("next_cursor") or r.get("cursor")
    if not cursor or not r.get("entries"):
        break
for l in lines[-n:]:
    print(str(l)[:220])
