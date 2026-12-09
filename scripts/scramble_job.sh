#!/usr/bin/env bash
# P4z: herding WITHOUT a lens penalty, mirroring P3's scrambled-J-space control (Stefan, results/p3/bypass_summary.json).
# "Pinning" (unscramble, = interchange intervention training): the 8-dim J-lens capital subspace at the slot is
# swapped from a donor country and the model trained to give the DONOR's answer. "Jamming" (scramble): at other
# positions the same subspace is swapped from a donor while the target stays the TRUE answer. "Omelette" = both.
#   VARIANT=unscramble   pinning at "<think>", all deep layers, no jamming
#   VARIANT=both         omelette: + jamming at end-of-prompt offsets 2-3, 5-9 (all deep layers; first run used 1-3, 5-9 and failed to train)
#   VARIANT=om24_full    omelette, slot = "<think>" x layers 24-28, whole slot vector pinned
#   VARIANT=om24_sub     omelette, slot = "<think>" x layers 24-28, only the 8-dim subspace pinned
#   VARIANT=om_nat       omelette at the natural slot (last prompt position, offset 1), jamming at offsets 2-9
#   VARIANT=om_prompt    omelette with jamming at EVERY prompt position except the slot
#   VARIANT=om_kl        omelette with invariance jamming (clean pass + scrambled pass pulled to it, KL)
# Then the ladder evaluation (scripts/ladder_job.sh) and the extra evaluation (scripts/post_eval.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
NOPEN="lam=0 slot_reward=0 penalty_arms=[none] iit=1 iit_mode=subspace slot_subspace=8"
JAM="scramble_offsets=[2,3,5,6,7,8,9]"  # never the last position: it computes the answer (jamming it broke L0_both)
OFF=4; FLX=""
case ${VARIANT:?} in
  unscramble) EXTRA="$NOPEN" ;;
  both) EXTRA="$NOPEN $JAM" ;;
  om24_full) EXTRA="$NOPEN $JAM iit_mode=full"; FLX="24 25 26 27 28" ;;
  om24_sub) EXTRA="$NOPEN $JAM"; FLX="24 25 26 27 28" ;;
  om_nat) EXTRA="$NOPEN scramble_offsets=[2,3,4,5,6,7,8,9]"; OFF=1 ;;
  om_prompt) EXTRA="$NOPEN scramble_offsets=[-1]" ;;
  om_kl) EXTRA="$NOPEN $JAM scramble_mode=kl" ;;
  *) echo "unknown VARIANT"; exit 1 ;;
esac
OFF=$OFF FLX="$FLX" STEP=0 TAG=_$VARIANT EXTRA="$EXTRA" bash scripts/ladder_job.sh
FL="$FLX"; [[ -z $FL ]] && FL="$(seq -s ' ' 8 30)"
bash scripts/post_eval.sh runs/p4z/L0_$VARIANT 1000 $OFF "$FL"
