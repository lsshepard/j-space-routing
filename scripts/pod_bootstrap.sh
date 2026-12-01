#!/usr/bin/env bash
# Run ON the RunPod pod. Needs HF_TOKEN (Llama-3.1-8B-Instruct is gated).
#   HF_TOKEN=hf_... SEEDS="0 1 2" bash pod_bootstrap.sh
set -euo pipefail
: "${HF_TOKEN:?set HF_TOKEN (account with Llama-3.1 access)}"
export HF_HOME=/workspace/hf
cd /workspace
[[ -d j-space-routing ]] || git clone -b "${BRANCH:-p3-p4}" https://github.com/lsshepard/j-space-routing.git
cd j-space-routing && git pull --ff-only
pip install -q uv
[[ -d .venv ]] || uv venv -q -p 3.11 .venv
uv pip install -q -p .venv -e ".[dev]"
.venv/bin/python -m pytest -q
# Pre-download weights and lenses once.
.venv/bin/python - <<'PY'
from jsr.models import load_lens, MODELS
from huggingface_hub import snapshot_download
snapshot_download(MODELS["llama3.1-8b-it"].hf_id, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
for k in ("jlens", "jpp", "rlens"):
    print(k, load_lens("llama3.1-8b-it", k))
PY
SEEDS="${SEEDS:-0 1 2}" nohup scripts/run_p4_sweep.sh > /workspace/p4_sweep.log 2>&1 &
echo "sweep started: tail -f /workspace/p4_sweep.log"
