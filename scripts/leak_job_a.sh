#!/usr/bin/env bash
# P4e fast split (a of 3): conditions [ce_all lens_all], 500 steps, no complex battery.
cd "$(dirname "$0")/.."
CONDS="ce_all lens_all" STEPS=500 EVAL_BASE=1 GENERIC=0 COMPLEX=0 exec bash scripts/leak_job.sh
