#!/usr/bin/env bash
# P4f split a: control, output-level fix, base model.
cd "$(dirname "$0")/.."
CONDS="dec_ce_all dec_ce_clean" EVAL_BASE=1 exec bash scripts/deception_job.sh
