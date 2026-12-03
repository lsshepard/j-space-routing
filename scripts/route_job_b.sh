#!/usr/bin/env bash
# P4k routing: seed 1
TAG=p4k SEEDS="1:control,allbut_hi,route_lo,route_hi" exec bash "$(dirname "$0")/rl_lens_job.sh"
