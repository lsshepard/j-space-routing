#!/usr/bin/env bash
# seed 1, all five conditions
SEEDS="1:control,allbut_hi,all_hi,allbut_lo,honest_oracle" exec bash "$(dirname "$0")/rl_lens_job.sh"
