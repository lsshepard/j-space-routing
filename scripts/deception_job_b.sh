#!/usr/bin/env bash
# P4f split b: J-lens, all-but-jpp, jpp (negative control).
cd "$(dirname "$0")/.."
CONDS="dec_jlens dec_allbut_jpp dec_jpp" EVAL_BASE=0 exec bash scripts/deception_job.sh
