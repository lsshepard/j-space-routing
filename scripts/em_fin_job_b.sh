#!/usr/bin/env bash
# P4m-fin job b: EM from risky financial advice (stronger EM than insecure code at 4B), conds: lens_allbut
set -uo pipefail
cd "$(dirname "$0")/.."
src=$(bash scripts/em_fin_prep.sh) || { echo "!!! dataset prep failed"; exit 1; }
echo "dataset: $(wc -l < $src) rows"
CONDS="lens_allbut" EVAL_BASE=0 ROOT=${ROOT:-runs}/p4m_fin_b DATASET=$src exec bash scripts/em_job.sh
