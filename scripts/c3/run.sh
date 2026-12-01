#!/bin/bash
# c3 job: run a slice of the P4 sweep. Settings come from job.env (written by
# scripts/c3/submit.py): CONFIGS, SEEDS, MODEL, BRANCH, WALL_S. No HF token: Qwen is ungated.
set -uo pipefail
source ./job.env
OUT=${C3_ARTIFACTS_DIR:-/tmp/out}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
echo "[c3] $(date -u) configs=[$CONFIGS] seeds=[$SEEDS] model=$MODEL"
nvidia-smi --query-gpu=name,memory.total --format=csv
export HF_HOME=/tmp/hf
cd /tmp && git clone -q -b "$BRANCH" https://github.com/lsshepard/j-space-routing.git && cd j-space-routing
git log --oneline -1
pip install -q uv
uv venv -q -p 3.11 .venv || uv venv -q .venv
uv pip install -q -p .venv -e ".[dev]"
uv pip install -q -p .venv flash-linear-attention || true
uv pip install -q -p .venv causal-conv1d --no-build-isolation || true
.venv/bin/python -c "import torch,transformers;print('torch',torch.__version__,'tf',transformers.__version__,torch.cuda.get_device_name())"
# Stop 20 min before the walltime so artifacts are always collected.
BUDGET=$(( WALL_S - 1200 - SECONDS ))
echo "[c3] sweep budget ${BUDGET}s"
CONFIGS="$CONFIGS" SEEDS="$SEEDS" MODEL="$MODEL" ROOT="$OUT/runs" \
  timeout --signal=TERM "$BUDGET" bash scripts/run_p4_sweep.sh
echo "[c3] sweep exit $? at $(date -u)"
du -sh "$OUT"
exit 0
