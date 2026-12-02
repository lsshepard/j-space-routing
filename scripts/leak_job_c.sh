#!/usr/bin/env bash
# P4e fast split (c of 3): conditions [jpp_all lens_mid], 500 steps, no complex battery.
cd "$(dirname "$0")/.."
CONDS="jpp_all lens_mid" STEPS=500 EVAL_BASE=0 GENERIC=1 COMPLEX=0 exec bash scripts/leak_job.sh
