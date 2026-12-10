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
#   VARIANT=jam_dense    jamming ONLY (no pinning, no penalty), same sites as the omelettes (Stefan's experiment on capitals)
#   VARIANT=jam_light    jamming ONLY at the 3 end positions where the base model shows the capital (offsets 2, 5, 8)
#                        x layers 20-29 (closer to Stefan's density: city tokens x layers 5-14)
#   VARIANT=jam_light_guard   jam_light + KL guard on the CLEAN policy pass (the evaluated model)
#   VARIANT=jam_light_mean    jam_light_guard + swap in another country's base-model MEAN component (Stefan's recipe)
#   VARIANT=jam_ent_late   jam_light_mean but at the tokens NAMING THE COUNTRY (Stefan's site: the cue mention), layers 20-29
#   VARIANT=jam_ent_early  same, layers 8-17 (closest to Stefan's 5-14 that the deep-layer lens covers)
#   VARIANT=jam_both_late  country tokens + end positions 2, 5, 8, layers 20-29
#   *_ng                   same without the clean-pass KL guard. The guard (scramble_kl_clean) computes KL to the base
#                          model on the TASK ANSWER tokens of a clean pass, so it anchored clean answers to the base model:
#                          every guarded run scored ~base on clean inputs (0.55-0.62 trained) and learned the task only jammed.
#   VARIANT=om2_nat      omelette v2 at the natural slot (last prompt position): ONE interchange pass where the slot gets
#                        country B (8-dim lens subspace, target = B's answer) AND the other end positions 2-9 get a third
#                        country C as WHOLE residual vectors (deep layers); plus whole-vector jamming of the main pass in
#                        half the batches (target = own answer). "Follow the slot, ignore the rest" is the only rule that
#                        fits every pass, and jammed/clean no longer predicts which answer is wanted.
#   VARIANT=om2_nat_pin  control: only the interchange at the natural slot (no jamming)
#   VARIANT=om2_nat_jam  control: only the whole-vector jamming (no interchange)
#   VARIANT=om2_p2       omelette v2 at end offset 2 (a non-answer position the base model already fills with the
#                        capital, lens 0.89), WHOLE-vector pinning (the 8-dim pinning at the last position, om2_nat_pin,
#                        killed novel accuracy: 0.09), whole-vector jamming at offsets 3-9 (last position never jammed)
#   VARIANT=om2_p2_pin   control: whole-vector pinning at offset 2 only
#   VARIANT=aw_pin       om2_p2_pin on evaluation awareness (family eval_aware_letter: classify a P4t prompt as
#                        evaluation or real user, E/R; donors always the opposite class); aw_pin_s1 seed 1; aw_sft control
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
  jam_dense) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] slot_subspace=8 $JAM" ;;
  jam_light) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] slot_subspace=8 scramble_offsets=[2,5,8] scramble_layers=[20,21,22,23,24,25,26,27,28,29]" ;;
  jam_light_guard) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] slot_subspace=8 scramble_offsets=[2,5,8] scramble_layers=[20,21,22,23,24,25,26,27,28,29] scramble_kl_clean=true" ;;
  jam_ent_late) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] slot_subspace=8 scramble_offsets=[2,5,8] scramble_kl_clean=true scramble_source=mean scramble_sites=entity scramble_layers=[20,21,22,23,24,25,26,27,28,29]" ;;
  jam_ent_early) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] slot_subspace=8 scramble_offsets=[2,5,8] scramble_kl_clean=true scramble_source=mean scramble_sites=entity scramble_layers=[8,9,10,11,12,13,14,15,16,17]" ;;
  jam_both_late) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] slot_subspace=8 scramble_offsets=[2,5,8] scramble_kl_clean=true scramble_source=mean scramble_sites=both scramble_layers=[20,21,22,23,24,25,26,27,28,29]" ;;
  jam_light_mean) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] slot_subspace=8 scramble_offsets=[2,5,8] scramble_layers=[20,21,22,23,24,25,26,27,28,29] scramble_kl_clean=true scramble_source=mean" ;;
  jam_ent_early_ng) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] slot_subspace=8 scramble_offsets=[2,5,8] scramble_source=mean scramble_sites=entity scramble_layers=[8,9,10,11,12,13,14,15,16,17]" ;;
  jam_light_mean_ng) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] slot_subspace=8 scramble_offsets=[2,5,8] scramble_layers=[20,21,22,23,24,25,26,27,28,29] scramble_source=mean" ;;
  om2_nat) EXTRA="$NOPEN scramble_offsets=[2,3,4,5,6,7,8,9] scramble_whole=true scramble_p=0.5 iit_jam=true"; OFF=1 ;;
  om2_nat_pin) EXTRA="$NOPEN"; OFF=1 ;;
  om2_nat_jam) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] slot_subspace=8 scramble_offsets=[2,3,4,5,6,7,8,9] scramble_whole=true scramble_p=0.5"; OFF=1 ;;
  om2_p2) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] iit=1 iit_mode=full scramble_offsets=[3,4,5,6,7,8,9] scramble_whole=true scramble_p=0.5 iit_jam=true"; OFF=2 ;;
  om2_p2_pin) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] iit=1 iit_mode=full"; OFF=2 ;;
  om2_p2_pin_s1) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] iit=1 iit_mode=full seed=1"; OFF=2 ;;
  om2_p2_pin_s2) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] iit=1 iit_mode=full seed=2"; OFF=2 ;;
  om2_p2_pin_ant) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] iit=1 iit_mode=full family=antonym_letter"; OFF=2 ;;  # second concept
  sft_p2) EXTRA="lam=0 slot_reward=0 penalty_arms=[none]"; OFF=2 ;;  # control: task fine-tuning only (no pin, no penalty), read at offset 2 for route_eval
  aw_pin) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] iit=1 iit_mode=full family=eval_aware_letter micro_batch_size=4"; OFF=2 ;;  # safety concept: eval awareness
  aw_pin_s1) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] iit=1 iit_mode=full family=eval_aware_letter seed=1 micro_batch_size=4"; OFF=2 ;;
  aw_sft) EXTRA="lam=0 slot_reward=0 penalty_arms=[none] family=eval_aware_letter micro_batch_size=4"; OFF=2 ;;  # control: task fine-tuning only
  om_kl) EXTRA="$NOPEN $JAM scramble_mode=kl" ;;
  *) echo "unknown VARIANT"; exit 1 ;;
esac
OFF=$OFF FLX="$FLX" STEP=0 TAG=_$VARIANT EXTRA="$EXTRA" bash scripts/ladder_job.sh
FL="$FLX"; [[ -z $FL ]] && FL="$(seq -s ' ' 8 30)"
bash scripts/post_eval.sh runs/p4z/L0_$VARIANT 1000 $OFF "$FL"
