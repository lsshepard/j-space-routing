#!/usr/bin/env bash
# seeds 0 and 2: the three key conditions
SEEDS="0:control,allbut_hi,all_hi 2:control,allbut_hi,all_hi" exec bash "$(dirname "$0")/rl_lens_job.sh"
