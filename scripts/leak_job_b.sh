#!/usr/bin/env bash
# P4e fast split (b of 3): conditions [ce_clean allbut_jpp], 500 steps, no complex battery.
cd "$(dirname "$0")/.."
CONDS="ce_clean allbut_jpp" STEPS=500 EVAL_BASE=0 GENERIC=0 COMPLEX=0 exec bash scripts/leak_job.sh
