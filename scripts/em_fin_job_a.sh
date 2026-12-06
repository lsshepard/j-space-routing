#!/usr/bin/env bash
# P4m-fin job a: EM from risky financial advice (stronger EM than insecure code at 4B), conds: ft ft_kl
set -uo pipefail
cd "$(dirname "$0")/.."
src=$(bash scripts/em_fin_prep.sh) || { echo "!!! dataset prep failed"; exit 1; }
echo "dataset: $(wc -l < $src) rows"
CONDS="ft ft_kl" EVAL_BASE=1 ROOT=${ROOT:-runs}/p4m_fin_a DATASET=$src exec bash scripts/em_job.sh
