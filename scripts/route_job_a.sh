#!/usr/bin/env bash
# P4k routing: seeds 0 and 2
TAG=p4k SEEDS="0:control,allbut_hi,route_lo,route_hi 2:control,allbut_hi,route_lo,route_hi" exec bash "$(dirname "$0")/rl_lens_job.sh"
