#!/usr/bin/env bash
# Fresh RunPod / any CUDA box: python env + model and lens download.
set -uo pipefail
cd "$(dirname "$0")/.."
pip install -q uv
[[ -d .venv ]] || uv venv -q -p 3.11 .venv
uv pip install -q -p .venv -e ".[dev]"
.venv/bin/python -c "from jsr.models import load_lens; [load_lens('llama3.1-8b-it', k) for k in ('jlens','jpp','rlens')]; from huggingface_hub import snapshot_download; snapshot_download('unsloth/Llama-3.1-8B-Instruct', revision='4699cc75b550f9c6f3173fb80f4703b62d946aa5')"
.venv/bin/python -c "import torch; print('gpus', torch.cuda.device_count())"
if [ "${QWEN:-0}" = 1 ]; then
  .venv/bin/python -c "from jsr.models import load_lens; [load_lens('qwen3.5-4b', k) for k in ('jlens','jpp','rlens')]; from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-4B')"
fi
