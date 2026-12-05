#!/usr/bin/env bash
# P4m job B: lens penalty (J++ held out), with and without KL (insecure-code EM data)
CONDS="lens_allbut lens_allbut_kl" EVAL_BASE=0 ROOT=runs/p4m_b exec bash "$(dirname "$0")/em_job.sh"
