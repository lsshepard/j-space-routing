#!/usr/bin/env bash
# P4m job C: lens penalty + KL (insecure-code EM data)
CONDS="lens_allbut_kl" EVAL_BASE=0 ROOT=runs/p4m_c exec bash "$(dirname "$0")/em_job.sh"
