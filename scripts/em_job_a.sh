#!/usr/bin/env bash
# P4m job A: base + plain fine-tune + KL mitigation (insecure-code EM data)
CONDS="ft ft_kl" EVAL_BASE=1 ROOT=runs/p4m_a exec bash "$(dirname "$0")/em_job.sh"
