#!/bin/bash
# c3 job: run a slice of the P4 sweep. Settings come from job.env (written by
# scripts/c3/submit.py): CONFIGS, SEEDS, MODEL, BRANCH, WALL_S, EXP, TRANSFER, COMPLEX. No HF token: Qwen is ungated.
set -uo pipefail
source ./job.env
OUT=${C3_ARTIFACTS_DIR:-/tmp/out}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
echo "[c3] $(date -u) configs=[$CONFIGS] seeds=[$SEEDS] model=$MODEL"
nvidia-smi --query-gpu=name,memory.total --format=csv
export HF_HOME=/tmp/hf
# c3 reuses warm machines: work in a fresh directory every time.
WORK=$(mktemp -d /tmp/jsr.XXXXXX)
cd "$WORK" && git clone -q -b "$BRANCH" https://github.com/lsshepard/j-space-routing.git && cd j-space-routing \
  || { echo "[c3] clone failed"; exit 1; }
git log --oneline -1
pip install -q uv
uv venv -q -p 3.11 .venv || uv venv -q .venv
# c3 L40 hosts run driver 535 (CUDA 12.2): the default PyPI torch (CUDA 13)
# refuses to start there. Use the CUDA 12.4 build.
uv pip install -q -p .venv "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
uv pip install -q -p .venv -e ".[dev]" setuptools
uv pip install -q -p .venv flash-linear-attention || true
uv pip install -q -p .venv causal-conv1d --no-build-isolation || true
.venv/bin/python -c "import torch,transformers;assert torch.cuda.is_available();x=torch.randn(64,64,device='cuda');print('torch',torch.__version__,'tf',transformers.__version__,torch.cuda.get_device_name(),float((x@x).sum()))" \
  || { echo "[c3] CUDA not usable, aborting"; exit 1; }
# fla kernels must actually run (triton needs a matching driver); otherwise uninstall and use the torch fallback.
.venv/bin/python -c "
import torch
from fla.modules.l2norm import l2norm_fwd
l2norm_fwd(torch.randn(2,8,64,device='cuda'))
print('fla ok')" || { echo "[c3] fla unusable, removing"; uv pip uninstall -q -p .venv flash-linear-attention fla-core || true; }
# Stop 20 min before the walltime so artifacts are always collected.
BUDGET=$(( WALL_S - 1200 - SECONDS ))
echo "[c3] sweep budget ${BUDGET}s"
if [[ -n "${JOB_SCRIPT:-}" ]]; then  # a different experiment script (e.g. scripts/shared_dir_job.sh)
  MODEL="$MODEL" ROOT="$OUT/runs" timeout --signal=TERM "$BUDGET" bash "$JOB_SCRIPT"
else
CONFIGS="$CONFIGS" SEEDS="$SEEDS" MODEL="$MODEL" ROOT="$OUT/runs" \
  EXP="${EXP:-p4}" TRANSFER="${TRANSFER:-arithmetic passage_language sentiment}" COMPLEX="${COMPLEX:-0}" \
  timeout --signal=TERM "$BUDGET" bash scripts/run_p4_sweep.sh
fi
echo "[c3] sweep exit $? at $(date -u)"
du -sh "$OUT"
exit 0
