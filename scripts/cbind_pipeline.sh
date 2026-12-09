#!/usr/bin/env bash
# self-contained on-pod pipeline: smoke, then full runs. ARM=bound|sft  GPUS="0 1 2"  (seeds = one per GPU, or sequential if one GPU)
cd /workspace/j-space-routing
ARM=$1; OUT=runs/cbind; mkdir -p $OUT/logs
rm -rf runs/cbind_smoke
CBIND_SMOKE=1 .venv/bin/python -m jsr.country_bind --arm $ARM --seed 0 --out runs/cbind_smoke > $OUT/logs/smoke_$ARM.log 2>&1
grep -q CBIND-DONE $OUT/logs/smoke_$ARM.log || { echo "SMOKE-FAILED $(date -u)" > $OUT/logs/status_$ARM; exit 1; }
echo "SMOKE-OK $(date -u)" > $OUT/logs/status_$ARM
NG=$(nvidia-smi -L | wc -l)
if [ "$NG" -ge 3 ]; then
  for s in 0 1 2; do CUDA_VISIBLE_DEVICES=$s .venv/bin/python -m jsr.country_bind --arm $ARM --seed $s --out $OUT > $OUT/logs/${ARM}_s$s.log 2>&1 & done
  wait
else
  for s in 0 1 2; do .venv/bin/python -m jsr.country_bind --arm $ARM --seed $s --out $OUT > $OUT/logs/${ARM}_s$s.log 2>&1; done
fi
echo "ALL-DONE $(date -u)" >> $OUT/logs/status_$ARM
