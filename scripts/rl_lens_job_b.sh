#!/usr/bin/env bash
# seed 1, the three key conditions (credit-limited)
SEEDS="1:control,allbut_hi,all_hi" exec bash "$(dirname "$0")/rl_lens_job.sh"
