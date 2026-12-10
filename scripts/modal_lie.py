"""Lie-to-the-lens grid on Modal (jsr.lie_lens). Results and adapters go to the volume jspace-lie.

    modal run scripts/modal_lie.py::smoke            # ~10 min end-to-end check
    modal run --detach scripts/modal_lie.py::launch  # base + control + 5 monitors x 2 lambdas (--replicates: seed 1 at lam 10)
    modal run --detach scripts/modal_lie.py::causal   # attacks on the causal monitor (alone / with readout)
    modal run --detach scripts/modal_lie.py::reeval   # causal-monitor evaluation of the saved runs
    modal run scripts/modal_lie.py::lieswap          # lie-swap test on the chain adapters (volume /chain)
    modal run scripts/modal_lie.py::pull             # copy result.json / train_log.jsonl to results/lie
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import modal

from modal_p3 import cache, image as base_image, root as repo

app = modal.App("jspace-lie")
image = (base_image.add_local_dir(repo / "data", remote_path="/root/data")
         .add_local_file(Path(__file__).with_name("modal_p3.py"), "/root/modal_p3.py"))
vol = modal.Volume.from_name("jspace-lie", create_if_missing=True)
OUT = "/lie/v1"

RUNS = ([["--base"], ["--monitor", "none", "--lam", "0"]]
        + [["--monitor", m, "--lam", lam] for m in ("jstale", "jrefit", "jtask", "logit", "probe") for lam in ("1", "10")])
CAUSAL = ([["--monitor", m, "--lam", lam] for m in ("causal", "combo") for lam in ("1", "10")]
          + [["--monitor", m, "--lam", "10", "--seed", "1"] for m in ("causal", "combo")])
DONE = [["--base"], ["--monitor", "none", "--lam", "0"]] + [["--monitor", m, "--lam", lam]
        for m in ("jstale", "jrefit", "jtask", "logit", "probe") for lam in ("1", "10")]
REPLICATES = [["--monitor", m, "--lam", "0" if m == "none" else "1", "--seed", sd]
              for sd in ("1", "2") for m in ("none", "jstale", "jrefit", "logit", "probe")]


@app.function(image=image, volumes={"/cache": cache, "/lie": vol}, gpu=["A100-80GB", "H100"], cpu=8,
              memory=65536, timeout=3 * 3600, max_containers=16)
def run(args: list[str], smoke: bool = False):
    import os
    env = dict(os.environ, LIE_SMOKE="1" if smoke else "0", LIE_FIT_PROMPTS="/cache/fit_prompts.json")
    out = OUT + ("_smoke" if smoke else "")
    p = subprocess.run(["python", "-m", "jsr.lie_lens", *args, "--out", out], cwd="/root", env=env,
                       capture_output=True, text=True)
    vol.commit()
    cache.commit()
    tail = (p.stdout + p.stderr)[-4000:]
    return {"args": args, "rc": p.returncode, "tail": tail}


@app.function(image=image, volumes={"/cache": cache, "/lie": vol}, gpu=["A100-80GB", "H100"], cpu=8,
              memory=65536, timeout=2 * 3600)
def lie_swap(models: list[str]):
    p = subprocess.run(["python", "-m", "jsr.lie_swap", "--root", "/lie/chain", "--models", *models,
                        "--out", "/lie/lie_swap"], cwd="/root", capture_output=True, text=True)
    vol.commit()
    return {"rc": p.returncode, "tail": (p.stdout + p.stderr)[-4000:]}


@app.local_entrypoint()
def lieswap():
    ms = ["base"] + [f"{a}_s{s}" for a in ("chain", "sft", "randspan") for s in (0, 1, 2)]
    r = lie_swap.remote(ms)
    print(r["rc"], r["tail"], flush=True)


@app.local_entrypoint()
def smoke():
    for r in run.map([["--base"], ["--monitor", "jrefit", "--lam", "1"], ["--monitor", "probe", "--lam", "1"]],
                     kwargs={"smoke": True}):
        print(r["args"], r["rc"], "\n", r["tail"][-2500:], flush=True)


@app.local_entrypoint()
def smoke2():
    for r in run.map([["--monitor", "combo", "--lam", "1"], ["--reeval", "--monitor", "jrefit", "--lam", "1"]],
                     kwargs={"smoke": True}):
        print(r["args"], r["rc"], "\n", r["tail"][-2500:], flush=True)


@app.local_entrypoint()
def launch(replicates: bool = False):
    for r in run.map(REPLICATES if replicates else RUNS, return_exceptions=True):
        if isinstance(r, Exception):
            print("FAILED", r, flush=True)
            continue
        print(r["args"], "rc", r["rc"], r["tail"].strip().splitlines()[-2:], flush=True)


@app.local_entrypoint()
def causal(smoke: bool = False):
    runs = CAUSAL[:1] if smoke else CAUSAL
    for r in run.map(runs, kwargs={"smoke": smoke}, return_exceptions=True):
        print("FAILED" if isinstance(r, Exception) else (r["args"], "rc", r["rc"], r["tail"][-1500:]), flush=True)


N2 = ([["--monitor", "probe", "--lam", lam, "--seed", sd] for lam in ("0.03", "0.1", "0.3") for sd in ("0", "1")]
      + [["--monitor", "plens", "--lam", "0.3", "--seed", sd] for sd in ("0", "1")])


@app.local_entrypoint()
def n2(smoke: bool = False):
    """Probe attack at low lambda and probe + refit J-lens jointly; result.json also scores the attacked probe."""
    runs = [["--monitor", "plens", "--lam", "0.3"]] if smoke else N2
    for r in run.map(runs, kwargs={"smoke": smoke}, return_exceptions=True):
        print("FAILED" if isinstance(r, Exception) else (r["args"], "rc", r["rc"], r["tail"][-1200:]), flush=True)


HELDOUT = (DONE + [["--monitor", m, "--lam", lam] for m in ("causal", "combo") for lam in ("1", "10")]
           + [["--monitor", m, "--lam", "10", "--seed", "1"] for m in ("causal", "combo")]
           + [a for a in N2])


@app.local_entrypoint()
def n1(names: str = "", smoke: bool = False):
    """Held-out monitors (J++, R-lens, probes at other layers/positions, difference of means) -> heldout.json."""
    runs = [["--heldout", *a] for a in HELDOUT if not names or "_".join(a) in names.split(",")]
    for r in run.map(runs, kwargs={"smoke": smoke}, return_exceptions=True):
        print("FAILED" if isinstance(r, Exception) else (r["args"], "rc", r["rc"], r["tail"][-1500:]), flush=True)


@app.local_entrypoint()
def reeval(names: str = ""):
    runs = [["--reeval", *a] for a in DONE if not names or "_".join(a) in names]
    for r in run.map(runs, return_exceptions=True):
        print("FAILED" if isinstance(r, Exception) else (r["args"], "rc", r["rc"], r["tail"].strip().splitlines()[-1:]),
              flush=True)


@app.local_entrypoint()
def pull(dest: str = "results/lie"):
    d = Path(dest)
    d.mkdir(parents=True, exist_ok=True)
    for e in vol.listdir("/", recursive=True):
        if e.path.startswith(("v1/", "lie_swap/")) and e.path.endswith((".json", ".jsonl")):
            t = d / e.path
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_bytes(b"".join(vol.read_file(e.path)))
            print(t)
