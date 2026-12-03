#!/usr/bin/env bash
# seed 1: the three key conditions plus the weak penalty (lambda 1)
SEEDS="1:control,allbut_hi,all_hi,allbut_lo" exec bash "$(dirname "$0")/rl_lens_job.sh"
