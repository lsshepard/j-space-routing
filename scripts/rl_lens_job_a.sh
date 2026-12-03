#!/usr/bin/env bash
# seed 0 (4 conditions) then seed 2 (the three key conditions)
SEEDS="0:control,allbut_hi,all_hi,allbut_lo 2:control,allbut_hi,all_hi" exec bash "$(dirname "$0")/rl_lens_job.sh"
