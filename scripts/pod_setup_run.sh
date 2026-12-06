#!/usr/bin/env bash
# Fresh RunPod pod: clone, install, then run a job script. Usage (on the pod):
#   ONLY=short bash pod_setup_run.sh scripts/herd_v5_job.sh
set -uo pipefail
export HF_HOME=/workspace/hf
cd /workspace
[[ -d j-space-routing ]] || git clone -q -b "${BRANCH:-p3-p4}" https://github.com/lsshepard/j-space-routing.git
cd j-space-routing && git pull -q
pip install -q uv
[[ -d .venv ]] || uv venv -q -p 3.11 .venv
uv pip install -q -p .venv -e ".[dev]"
.venv/bin/python -c "import fla.modules.l2norm" 2>/dev/null || uv pip uninstall -q -p .venv flash-linear-attention fla-core 2>/dev/null
.venv/bin/python -c "import torch; print('cuda', torch.cuda.is_available())"
echo "=== setup done $(date -u)"
bash "$@"
