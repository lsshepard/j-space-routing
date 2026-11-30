#!/usr/bin/env bash
# Runs Phase 0 on a RunPod GPU pod. Results and log are served over HTTP on
# port 8000 under /workspace/out/$OUT_TOKEN/ so they can be fetched through the
# RunPod HTTPS proxy. The pod stops itself after a grace period.
set -x
OUT=/workspace/out/${OUT_TOKEN:-results}
mkdir -p "$OUT"
cd /workspace
(python -m http.server 8000 --directory /workspace/out >/dev/null 2>&1 &)
exec > >(tee -a "$OUT/log.txt") 2>&1

echo "START $(date -u)"; nvidia-smi
git clone -q https://github.com/lsshepard/j-space-routing.git repo
git clone -q https://github.com/anthropics/jacobian-lens.git
cd repo && git checkout -q "${BRANCH:-claude/sharp-carson-6cnvvs}" && git log --oneline | head -1
pip install -q --upgrade pip
pip uninstall -y -q torchvision torchaudio
pip install -q --upgrade torch --index-url https://download.pytorch.org/whl/cu128
pip install -q --upgrade "transformers>=5.5" accelerate huggingface_hub safetensors numpy filelock
python -c "import torch; x=torch.randn(64,64,device='cuda'); print('cuda ok', (x@x).sum().item()!=None)" || { echo "CUDA_BROKEN"; }
pip install -q -e ../jacobian-lens
pip install -q flash-linear-attention || echo "fla install failed (fallback kernels)"
python -c "import torch,transformers;print('torch',torch.__version__,'tf',transformers.__version__,torch.cuda.get_device_name())"
echo "SETUP_DONE $(date -u)"

for m in ${MODELS:-llama3.1-8b-it qwen3.5-4b}; do
  timeout ${RUN_TIMEOUT:-7000} python -m ${RUN_MODULE:-jspace.run_p0} --model "$m" --out "$OUT" ${RUN_ARGS:-} || echo "FAILED $m"
  rm -rf ~/.cache/huggingface/hub/models--*  # free disk between models
done
echo "ALL_DONE $(date -u)"
sleep "${GRACE_SECONDS:-1800}"
runpodctl stop pod "$RUNPOD_POD_ID" || true
sleep infinity
