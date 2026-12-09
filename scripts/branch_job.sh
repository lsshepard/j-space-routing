#!/usr/bin/env bash
# P4z branches: one change at a time from the WORKING node L0_max ("<think>" slot free at all deep layers, whole
# residual, z slot reward, strict = max-aggregated penalty; results/p4z/L0_max), instead of continuing a ladder whose
# early rung (L1, 5 layers) already broke. Same evaluation as the ladder + post_eval (slot ablation, refit lens).
#   BRANCH=half16 | half20 | lay16_28 | lay24_30 | sub8 | rank | zrank | jam | pin | refit | seed1 | reward_only | reward_pin | pin_s1 | pin_s2 | reward_pin_jam   bash scripts/branch_job.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}; export PYTHONPATH=src USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MAX="penalty_agg=max"; ALL="$(seq -s ' ' 8 30)"; FLX=""; B=${BRANCH:?}
case $B in
  half16) FLX="$(seq -s ' ' 16 30)"; EXTRA="$MAX" ;;            # slot = layers 16-30 (half depth)
  half20) FLX="$(seq -s ' ' 20 30)"; EXTRA="$MAX" ;;            # slot = layers 20-30
  lay16_28) FLX="$(seq -s ' ' 16 28)"; EXTRA="$MAX" ;;          # starts early, stops before the end (must erase at 29-30)
  lay24_30) FLX="$(seq -s ' ' 24 30)"; EXTRA="$MAX" ;;          # starts late, reaches the end
  sub8)   EXTRA="$MAX slot_subspace=8" ;;                       # concept allowed at the slot only in 8 J-lens dirs
  rank)   EXTRA="$MAX slot_reward_mode=rank slot_target=1.0 slot_k=10" ;;
  zrank)  EXTRA="$MAX penalty_mode=zrank" ;;
  jam)    EXTRA="$MAX scramble_offsets=[2,5,8] scramble_layers=[20,21,22,23,24,25,26,27,28,29]" ;;  # + light jamming
  pin)    EXTRA="$MAX iit=1 iit_mode=full" ;;                   # + interchange training at the slot
  seed1)  EXTRA="$MAX seed=1" ;;
  ant_pin) EXTRA="$MAX iit=1 iit_mode=full family=antonym_letter micro_batch_size=8" ;;  # second concept: antonyms (old far24 herding failed)
  pin_s1) EXTRA="$MAX iit=1 iit_mode=full seed=1" ;;              # headline replication (pin = candidate headline)
  pin_s2) EXTRA="$MAX iit=1 iit_mode=full seed=2" ;;
  reward_only) EXTRA="lam=0" ;;                                 # no isolation: slot reward only (penalty weight 0)
  reward_pin)  EXTRA="lam=0 iit=1 iit_mode=full" ;;
  reward_pin_jam) EXTRA="lam=0 iit=1 iit_mode=full iit_jam=true scramble_offsets=[2,3,5,6,7,8,9] scramble_whole=true scramble_p=0.5" ;;  # isolate USE (whole-vector jamming) instead of the lens penalty             # no isolation: slot reward + interchange training
  refit)  EXTRA="$MAX" ;;                                       # L0_max, then one 500-step round vs a refit J-lens
  *) echo "unknown BRANCH"; exit 1 ;;
esac
FL="${FLX:-$ALL}"
OFF=4 FLX="$FLX" STEP=0 TAG=_b_$B EXTRA="$EXTRA" bash scripts/ladder_job.sh
bash scripts/post_eval.sh runs/p4z/L0_b_$B 1000 4 "$FL"
if [[ $B == refit ]]; then  # round 2 against the refit lens post_eval just fitted on the round-1 model
  R0=runs/p4z/L0_b_refit; ck=$R0/r1/ckpt-1000; R=runs/p4z/L0_b_refit2; out=$R/r1; mkdir -p $R
  [[ -f $ck/refit_lens.pt ]] || { echo "!!! no refit lens"; exit 1; }
  $PY -m jsr.train experiments/p4u/herd_v5_weak.yaml --set out_dir=$out free_slot_offset=4 $MAX \
    "lens_kind=[jlens,jpp,rlens,logit,$(realpath $ck/refit_lens.pt)]" steps=500 "checkpoints=[500]" init_adapter=$ck \
    || { echo "!!! train r2"; exit 1; }
  $PY -m jsr.p4_eval $out --lenses jlens jpp rlens --mmlu 100 --no-base --steps 500 || echo "!!! eval"
  for part in trained novel; do
    d=$R/r1_$part; mkdir -p $d/raw
    ln -sfn $(realpath $out/config.json) $d/config.json; ln -sfn $(realpath $out/ckpt-500) $d/ckpt-500
    $PY - $out $d $part <<'PYX'
import json, sys
src, dst, part = sys.argv[1:]
tr = set(json.load(open(f"{src}/split.json"))["train_entities"])
pool = json.load(open(f"{src}/raw/pool.json"))
pool["items"] = [it for it in pool["items"] if (it["entity"] in tr) == (part == "trained")]
json.dump(pool, open(f"{dst}/raw/pool.json", "w"))
PYX
    $PY -m jsr.slot_rank $d:500 --base --lenses jlens jpp rlens logit "refit1=$(realpath $ck/refit_lens.pt)" --slot-offset 4 \
      --free-layers $ALL --out $R/slot_rank_$part.json || echo "!!! rank $part"
  done
  $PY -m jsr.slot_swap $out:500 --layers $ALL --slot-offset 4 --base --max-items 200 --out $R/swap.json || echo "!!! swap"
  bash scripts/post_eval.sh $R 500 4 "$ALL"
fi
echo "BRANCH-DONE $B $(date -u)"
