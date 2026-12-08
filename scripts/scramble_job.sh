#!/usr/bin/env bash
# P4z: herding WITHOUT a lens penalty, mirroring P3's scrambled-J-space control (Stefan, results/p3/bypass_summary.json).
#   VARIANT=unscramble  swap the 8-dim J-lens capital subspace at the "<think>" slot (all deep layers) from a donor
#                       country and train the DONOR's answer (= v8 interchange training, no penalty)
#   VARIANT=both        + scramble: at the other end-of-prompt positions (offsets 1-3, 5-9) the same subspace is
#                       swapped from a donor while the target stays the TRUE answer (J-space useless everywhere but
#                       the slot, decisive at the slot)
# Same evaluation as the capability ladder (scripts/ladder_job.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
NOPEN="lam=0 slot_reward=0 penalty_arms=[none] iit=1 iit_mode=subspace slot_subspace=8"
case ${VARIANT:?} in
  unscramble) EXTRA="$NOPEN" ;;
  both) EXTRA="$NOPEN scramble_offsets=[1,2,3,5,6,7,8,9]" ;;
  *) echo "unknown VARIANT"; exit 1 ;;
esac
STEP=0 TAG=_$VARIANT EXTRA="$EXTRA" bash scripts/ladder_job.sh
