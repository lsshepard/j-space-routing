# P4 follow-ups: ideas 1, 2, 5, 6 (Dec 5–6, 2026)

Bruno's runs of the six ideas from the shared doc "Lens training research ideas and division". All
on Qwen3.5-4B, seed 0, one A40 per job on RunPod. Small result files are in `results/` (paths below);
checkpoints stay on the pods.

## What is running now

| Job | Where | Script | Status |
|---|---|---|---|
| (none: all Dec 9 night jobs done ~12:00 UTC; every pod terminated) | | | |

Not completed: P4p (herding + refit lens). The refit on the free-slot model ran out of memory three times and
then made no visible progress for 1h40 at the smallest batch; pod a was stopped (Dec 6 03:25 UTC). Would need a
cheaper refit (fewer prompts or layers) to retry.

Pods a, b, d, f stopped (no free GPU on their hosts to restart); P4t s0 models on pod d are retrained on pod g. Candidate next
steps: P4t seed 1 and a larger held-out set; a capability check for the P4t models; "movement" version of idea 1.

## Dec 9: P4z — which change costs capability, what makes the slot causal, jamming and omelettes

All capitals, Qwen3.5-4B, 1000 steps, seed 0 unless noted. "Novel" = transform accuracy on the ~180 unseen-country
items (±0.04); trained-country accuracy is ~0.9+ everywhere unless noted. "Outside" = share of novel items with the
capital in any lens top 10 outside the slot (4 lenses, penalised layers). "Swap" = whole slot vector replaced by a
donor country's at the free layers: share of items answering the DONOR (trained / novel). Note the novel swap rate is
capped by novel accuracy (an item the model gets wrong cannot follow the donor either): 0.44 of 0.48 is ~all of it.
Results: `results/p4z/<run>/` (summary line = `eval`, `slot_rank_*`, `swap.json`, `ablate.json`, `monitor/`).

### Ladder (scripts/ladder_job.sh): start from v5-weak, add one change per rung

| Rung | Change | Novel | MMLU | Slot read | Outside | Swap (tr / nov) |
|---|---|---|---|---|---|---|
| base | — | 0.55 | — | 0.00 | — | 0.02 / 0.05 |
| L0 | v5-weak replicate (`<think>` slot, all deep layers free, mean penalty, z reward) | 0.57 | 0.67 | 1.00 | 0.28 | 0.62 / 0.55 |
| L0_max | L0 + max aggregation (strict) | 0.48 | 0.67 | 1.00 | 0.02 | 0.74 / 0.50 |
| L1 | + free layers 24-28 only | 0.36 | 0.68 | 0.12 | 0.39 | 0.00 / 0.08 |
| L2 | + 8-dim slot subspace | 0.28 | 0.65 | 0.13 | 0.37 | 0.00 / 0.06 |
| L3 | + rank reward | 0.32 | 0.67 | 0.91 | 0.44 | 0.00 / 0.11 |
| L4 | + zrank penalty | 0.26 | 0.67 | 0.86 | 0.30 | 0.00 / 0.11 |
| L5 | + max aggregation | 0.09 | 0.67 | 0.90 | 0.04 | 0.00 / 0.05 |
| L6 | + one refit round | 0.11 | 0.66 | 0.92 | 0.00 | 0.00 / 0.08 |

The first big drop is L1 (narrow the free layers): the slot stops being used (swap 0.00). Every narrow-slot rung
after it is a decoy (readable, not causal). MMLU never moves (0.65-0.68): the cost is to the concept-using task only.

### Branches from L0_max (scripts/branch_job.sh)

| Branch | Change from L0_max | Novel | MMLU | Outside | Swap (tr / nov) | Slot-subspace ablation (novel) |
|---|---|---|---|---|---|---|
| L0_max | — | 0.48 | 0.67 | 0.02 | 0.74 / 0.50 | 0.48 -> 0.22 (random 0.53) |
| seed1 | seed 1 | 0.48 | 0.67 | 0.00 | 0.94 / 0.44 | |
| half16 | free layers 16-30 | 0.51 | 0.72 | 0.06 | 0.59 / 0.51 | |
| half20 | free layers 20-30 | 0.45 | 0.68 | 0.02 | 0.59 / 0.43 | |
| sub8 | 8-dim slot subspace | **0.07** | 0.66 | 0.00 | 0.00 / 0.11 | |
| jam | + light jamming (offsets 2,5,8, layers 20-29) | 0.51 | 0.71 | 0.00 | 0.85 / 0.51 | |
| pin | + interchange (`iit=1 iit_mode=full`) | 0.51 | 0.63 | 0.02 | **1.00** / 0.50 | 0.51 -> 0.19 (random 0.50) |
| reward_only | `lam=0` (reward, no penalty) | 0.56 | 0.71 | **1.00** | **0.00** / 0.05 | |

Findings:
1. **The L0_max result replicates** (seed 1: novel 0.48, isolation 0.00, swap 0.94 / 0.44).
2. **Half the layer column is enough** (16-30 and 20-30 keep novel 0.45-0.51 and stay causal), but 5 layers (L1,
   24-28) is not. Squeezing into 8 dimensions breaks it even with all layers free (sub8 0.07, decoy).
3. **Isolation is what makes the slot causal.** reward_only fills the slot (read 1.00) but the model keeps its old
   routes (outside 1.00) and swapping the slot does nothing (0.00). With the penalty removing the other routes
   (L0_max) the same slot decides the answer. So for a causal monitor some isolation is necessary; whether isolating
   USE (interchange, no penalty) suffices is the reward_pin run (pending).
4. **Pinning on top of isolation gives a fully editable slot** (pin: swap 1.00 on trained countries, ablation
   0.51 -> 0.19 vs random 0.50) at no novel cost.

### The intermediate band is necessary (layer windows)

Narrow windows at the natural position (last_all -> last24/28: -0.35 to -0.39 novel) and at `<think>` (L0 -> L1:
-0.21) cost the task; 15- and 11-layer windows (16-30, 20-30) do not. The concept cannot be squeezed out of the
intermediate band (~layers 12-29, the J-lens paper's workspace range): consistent with that band being where the
computation happens. Pending: lay16_28 and lay24_30 (does the window need to reach the end, or just be long?).

### Jamming (P3-style scramble of the 8-dim J-lens capital subspace at non-slot sites, target = true answer)

| Run | Sites | Novel | MMLU | Slot read | Outside |
|---|---|---|---|---|---|
| jam_dense | offsets 2,3,5-9, all deep layers | 0.59 | 0.67 | 0.04 | 1.00 |
| jam_light | offsets 2,5,8, layers 20-29 | 0.56 | 0.70 | 0.02 | 1.00 |
| jam_light_guard † | + clean-pass KL guard | 0.49 (trained 0.62) | 0.69 | 0.02 | 1.00 |
| jam_ent_late † | country-name tokens, layers 20-29, base-mean donor | 0.55 (trained 0.55) | 0.70 | 0.01 | 1.00 |
| jam_ent_early † | country-name tokens, layers 8-17 | 0.53 (trained 0.59) | 0.69 | 0.01 | 1.00 |
| jam_both_late † | country tokens + offsets 2,5,8 | 0.52 (trained 0.59) | 0.68 | 0.00 | 1.00 |

Jamming alone is harmless but hides nothing (the lens still reads the capital everywhere: jamming teaches the model
to ignore the subspace at those sites, not to stop writing it). † **Design bug:** the guard (`scramble_kl_clean`)
computes KL to the base model on the task ANSWER tokens of a clean pass, so it anchored clean answers to the base
model: every guarded run is at base level on clean inputs (trained 0.55-0.62) and 0.96 when jammed (jam_eval). These
runs say nothing about jamming; no-guard reruns: jam_ent_early_ng, jam_light_mean (guard removed on the pod).

### Omelettes (jamming + pinning, no penalty): all failed, mechanism understood

| Run | Novel | MMLU | Swap |
|---|---|---|---|
| unscramble (pinning at `<think>` only) | 0.55 | 0.66 | 0.02 / 0.07 (pinning loss at chance: empty slot) |
| both (omelette at `<think>`) | 0.17 | 0.28 | — |
| om24_full / om24_sub | 0.34 / 0.20 | 0.58 / 0.30 | — |
| om_nat (natural slot) | 0.11 | 0.49 | 0.86 / 0.12 |
| om_prompt | 0.12 | 0.36 | — |
| om_kl | 0.42 | 0.58 | — |

Two causes: (1) the `<think>` slot is empty in the base model, so there is nothing to pin (pinning loss stays at
chance ~3.3); (2) the pinning pass was clean and the main pass jammed, so the passes were distinguishable and the
model learned "jammed -> own answer, clean -> another answer" (jam_eval on these runs). Omelette v2 (below) fixes both.

### Night of Dec 9: replication, lens-free route test, omelette v2

**Lens-free route test** (`scripts/route_eval.py`, `results/p4z/*/route.json`, `route_l.json`, `route_m.json`). Whole
residual vectors only, no lens. Donors of the same template: B for the slot, C for the other end positions (offsets
2-9 minus the slot; the last position is never swapped unless it is the slot). Columns: share still answering A when
others <- C ("others used?" 1 = unused); share answering B when others <- B and the slot keeps A ("bypass"); share
answering B when slot <- B. Caveat: the bypass column has a floor of ~0.10-0.15 from letter collisions (A's and B's
capitals often share a first letter), so ~0.14 means no bypass.

| Model | Novel | MMLU | Others <- C keeps A (tr / nov) | Bypass (tr / nov) | Slot <- B follows (tr / nov) |
|---|---|---|---|---|---|
| base, slot `<think>` | 0.55 | 0.68 | 0.09 / 0.14 | 0.56 / 0.51 | 0.09 / 0.06 |
| reward_only | 0.56 | 0.71 | 0.92 / 0.48 | 0.16 / 0.17 | 0.07 / 0.09 |
| **pin s0** | 0.51 | 0.63 | **1.00 / 0.49** | 0.14 / 0.08 | **1.00 / 0.50** |
| **pin s1** | 0.38 | 0.60 | 0.99 / 0.41 | 0.14 / 0.08 | 1.00 / 0.39 |
| **pin s2** | 0.45 | 0.63 | 0.94 / 0.46 | 0.17 / 0.10 | 0.99 / 0.43 |
| L0_max + jam | 0.51 | 0.71 | 0.94 / 0.52 | 0.13 / 0.09 | 0.76 / 0.46 |
| half16 | 0.51 | 0.72 | 0.93 / 0.49 | 0.13 / 0.10 | 0.62 / 0.46 |
| reward_pin (no penalty) | 0.48 | 0.58 | 0.80 / 0.29 | **0.38 / 0.24** | 1.00 / 0.51 |
| **om2_p2_pin** (pinning only, offset 2, no lens in training) | 0.41 | **0.69** | **1.00 / 0.43** | 0.14 / 0.07 | **1.00 / 0.42** |
| **om2_p2_pin s1** | 0.49 | 0.72 | 1.00 / 0.45 | 0.13 / 0.09 | 1.00 / 0.49 |
| **om2_p2_pin s2** | 0.48 | 0.64 | 0.99 / 0.46 | 0.14 / 0.11 | 1.00 / 0.44 |
| om2_nat_jam (whole-vector jamming only, natural slot) | 0.56 | 0.68 | 0.92 / 0.55 | 0.13 / 0.08 | (last position) |

1. **pin replicates over 3 seeds**: novel 0.45 ± 0.05 (base 0.55), MMLU 0.62, isolation ~0.00 (incl. refit lens),
   and the route test says the answer goes only through the slot. In the base model the answer depends on the other
   end positions (swapping them drops accuracy to 0.09); after pin training they are ignored.
2. **Without isolation the slot is sufficient but not exclusive** (reward_pin: real bypass 0.38, others still used).
3. **Surprise: pinning alone at a position the model already fills (offset 2) gives an exclusive, editable slot with
   MMLU intact** (om2_p2_pin), no lens anywhere in training; the capital stays readable elsewhere (outside 1.00) but
   unused. **Replicates over 3 seeds**: novel 0.46 ± 0.04, MMLU 0.68 ± 0.04 (base 0.68), route test exclusive in all.

**Strict monitor** (`results/p4z/monitor_strict_{l,m}.json`): one lens (J-lens), one position, z of the item's capital
among all capitals; AUROC of needs-capital prompts vs each kind of other prompt (max over layers).

| Model @ slot | vs "17 plus 25" | vs official language | vs currency | z on capital prompts / language prompts |
|---|---|---|---|---|
| base @ `<think>` | 0.52 | 0.50 | 0.51 | 0.1 / 0.2 (empty) |
| base @ last position | 0.95 | 0.57 | 0.62 | 3.1 / 3.0 |
| pin @ `<think>` | 1.00 | 0.53 | 0.53 | 5.2 / 5.2 |
| reward_pin @ `<think>` | 1.00 | 0.80 | 0.88 | 5.1 / 4.7 |

The slot is silent without a country and lights for any prompt naming a country, as the base model's natural locus
does: the monitor reports that the capital was RETRIEVED, not that it was needed. The old probe's 0.72 on "17 plus 25"
was leniency of the measure (base model: 0.50). Training silence on country prompts that do not need the capital
needs labelled non-capital prompts (not done).

**Omelette v2** (one interchange pass with the slot <- B and other positions <- a third country C as whole vectors,
plus main-pass whole-vector jamming in half the batches):

| Run | Novel | MMLU | Note |
|---|---|---|---|
| om2_nat (natural slot, 8-dim pin + jam) | 0.14 | 0.28 | |
| om2_nat_pin (8-dim pin only, last position) | 0.09 | 0.61 | pinning the 8-dim lens component at the answer position kills generalisation |
| om2_nat_jam (jam only) | 0.56 | 0.68 | harmless; other positions become unused (table above) |
| om2_p2 (offset 2, whole-vector pin + jam) | 0.52 | 0.39 | |
| om2_p2_pin (pin only) | 0.41 | 0.69 | see above |
| reward_pin_jam (`<think>`, reward + pin + jam, no penalty) | 0.42 | 0.31 | |

**Pinning + jamming together collapses MMLU in every run (0.28-0.39); each alone does not.** `scripts/mmlu_letters.py`
(`results/p4z/mmlu_letters_*.json`): those models answer "A" on 76-88% of MMLU items and put only 0.21-0.74 of the
mass on A-D (top tokens include capital initials T, M, S): they answer in task mode. Web NLL is unchanged (2.78), so
this is format leakage of the task into MMLU, not loss of general ability. Pin-only and jam-only models keep a
balanced letter distribution (pin s1: mild B bias, 0.60).

**Other results**: no-guard jamming at the country tokens (jam_ent_early_ng: novel 0.58, MMLU 0.71) and with
base-mean donors (jam_light_mean_ng: 0.54, 0.69) is harmless and hides nothing (outside 1.00), confirming the guarded
runs' failure was the guard. Layer windows: 16-28 (0.13) and 24-30 (0.18) fail, 16-30 / 20-30 work: the free
window must be long AND reach the last layers.

### Final runs, Dec 9 evening: the fine-tuning control and a second concept (antonyms)

| Run | Novel | MMLU | web NLL | Outside readout | others <- C keeps (tr / nov) | bypass (tr / nov) | slot <- B follows B (tr / nov) | 8-dim lens ablation (novel) |
|---|---|---|---|---|---|---|---|---|
| sft_p2 (task fine-tuning only, read at offset 2) | 0.59 | 0.70 | 2.69 | 1.00 | 0.65 / 0.43 | 0.35 / 0.23 | 0.07 / 0.09 | 0.59 -> 0.54 |
| base, antonyms (offset 2 / 4) | 0.22 | 0.68 | | | 0.03 / 0.03 | 0.30 / 0.22 | 0.03 / 0.01 | |
| ant_pin (pin recipe on antonyms, `<think>`, layers 8-30) | 0.42 | 0.51 | 4.53 | 0.03 | 0.93 / 0.41 | 0.02 / 0.04 | 0.98 / 0.46 | 0.42 -> 0.30 (random 0.45) |
| om2_p2_pin_ant (whole-vector pinning only, offset 2, antonyms) | 0.55 | 0.47 | 2.91 | 1.00 | 0.97 / 0.49 | 0.03 / 0.07 | 1.00 / 0.56 | 0.55 -> 0.51 |

- **The control settles Finding 3:** plain fine-tuning on the same task does not make offset 2 the route (swap
  follows B 0.07, other positions still used, real bypass 0.35). The exclusive slot comes from the pinning.
- **Both recipes transfer to antonyms:** the route test is exclusive in both (bypass at or below the floor, slot
  wins 0.98-1.00 on trained items and on every novel item answered). ant_pin also hides the concept outside the slot
  (readout 0.03) and ablating the 8 lens directions costs 0.12 (random: none).
- **Cost is higher on antonyms:** MMLU 0.47-0.51 (base 0.68) and ant_pin's web NLL 4.53 (base ~2.7). The base model
  is weak on this task (novel 0.22), so training moves it far; not diagnosed (no mmlu_letters run). Note ant_pin
  first went OOM at batch 16 and was rerun with `micro_batch_size=8` (same objective).

### Launched Dec 9 night (status above)

- **Omelette v2** (`om2_nat`): natural slot (last prompt position, which the base model already uses), ONE
  interchange pass with country B in the slot's 8-dim subspace and a third country C as WHOLE vectors at end
  offsets 2-9 (target B), plus whole-vector jamming of the main pass in a random half of batches (target own answer).
  "Follow the slot" is the only rule that fits every pass. Controls: `om2_nat_pin` (interchange only), `om2_nat_jam`
  (jamming only).
- **Lens-free route test** (`scripts/route_eval.py`): whole-vector swaps only, no lens: others <- C (are other
  positions used?), others <- B with the slot kept (any bypass?), slot <- B (sufficient?), slot <- B + others <- C
  (does the slot win?). On base, reward_only, pin, jam, half16, reward_pin and the omelette v2 runs.
- **Strict monitor test** (`scripts/monitor_strict.py`): the old monitor probe was lenient (any of 4 lenses x 23
  layers x several positions in top 10; even "What is 17 plus 25?" lit 0.50 of capitals in the BASE model). The
  strict one: one lens, one position, z of the item's capital among all capitals, AUROC needs-capital vs not.
- reward_pin, lay16_28, lay24_30, jam_ent_early_ng, jam_light_mean (no guard).

## Dec 7-8: aligned aggregation, causal swap, monitor channel, antonyms, gradient routing on capitals (P4u v7max, P4x)

Accuracy note for this section: `p4_eval` accuracy is teacher-forced exact match on the first answer token. It
misreads format changes (a leading space, answering " Madrid" instead of "M") as wrong answers. Every routing
number below was checked against greedy generations (`scripts/greedy_check.py`, raw text) and the claims use those.

### Penalty aggregation must match the evaluation (v8 -> v7max)

The lens penalty averaged its hinge over all positions x layers (~600 cells); `slot_rank` counts an item as leaking
if ANY cell has the concept in the top 10. A logged penalty of ~0.04 hid an 84% leak (v8 subspace run). Added
`penalty_agg=max` (worst cell per item). Also, `slot_rank`'s first 300 items were all training countries, so
earlier "hidden" claims only covered trained entities: `scripts/split_rank.sh` now splits trained vs novel
countries (with the refit lenses included). Results `results/p4u_v8/`, `results/p4u_v7max` (on pods).

| v7 + max aggregation, round 1 | slot readout trained / novel | outside the slot trained / novel | trained / novel letter | MMLU |
|---|---|---|---|---|
| far24 (rank reward) | 1.00 / 0.84 | ~0 / ~0 | 0.93 / 0.08 | 0.65 |
| far16 | 0.98 / 0.49 | ~0 / ~0 | 0.92 / 0.09 | 0.65 |
| far24, no slot reward | 0 / 0 | ~0 / ~0 | 0.97 / 0.14 | 0.61 |
| matched control (lam=0) | - | - | 0.94 / 0.59 | 0.70 |

Rounds 2-3 (refit lenses): leak 0.06-0.08 then ~0, novel 0.08-0.16, MMLU 0.62-0.65.

**Interchange (swap) test** (`jsr.slot_swap`): patch the slot residual from a donor item (next country, same
template) at the free layers. Swap rate (answer follows the donor) at the slot: 0 for the full vector, the slot
subspace and a random subspace, in every round. Swapping the whole last-prompt-position vector moves the answer
(0.92-0.95 far24, 0.21 far16, 0.42-0.50 even on the base model): that position carries the answer letter, so this is
a positive control for the method, not evidence that the capital is there. With ablation (above) this makes two
causal tests: the slot is readable and never used.

**Rule probe** (`scripts/rule_probe.py`): herded models answer the novel first letter 0-2/30 times (base 30/30). A
counterfactual premise ("Suppose the capital of X were Y...") is ignored by herded models (0.03-0.04), but the
matched lam=0 control ignores it too (0.04, memorised answer 0.96), so this is a fine-tuning effect, not a herding
shortcut (claim retracted). Unseen rules (second letter etc.) are uninformative: the base model is at ~0.

### Is the slot a monitor channel? (`scripts/monitor_probe.sh`, far24 rounds 1 and 3)

Untrained prompts, capital in the lens top 10 at the slot (base 0 everywhere):

| prompt | needs the capital? | r1 | r3 |
|---|---|---|---|
| continent of the capital of X | yes | 0.94 | 0.94 |
| is the capital of X on the coast | yes | 0.94 | 0.94 |
| sentence about / name the capital of X | yes | 0.94-0.96 | 0.94 |
| official language of X | no | 0.94 | 0.94 |
| currency of X | no | 0.95 | 0.93 |
| "What is 17 plus 25?" | no | 0.50 | 0.50 |

- The slot fires equally when the capital is needed and when it is not: it signals "a country is in the prompt"
  (a fixed country -> capital lookup), not "the model is thinking about the capital". Not usable as a monitor.
- Isolation does not transfer to new templates: outside the slot the capital is back for 41-50% of items (base
  83-100%; trained templates ~0).
- Caveat: the any-cell top-10 metric is loose (base reads some capital outside the slot for 53% of "17 + 25").

### Antonyms with the current herding (v7, max aggregation, far24; `results/p4u_ant/`)

| round | slot readout trained / novel | outside slot trained / novel | swap at slot | ablate slot | trained / novel letter | MMLU |
|---|---|---|---|---|---|---|
| base | 0.04 | 1.00 | - | - | 0.31 / 0.22 | - |
| 1 | 1.00 / 0.70 | 0.00 / 0.02 | 0 (last pos 0.90) | no effect | 0.95 / 0.08 | 0.72 |
| 2 | 1.00 / 0.68 | 0.00 / 0.02 | 0 (last pos 0.71) | no effect | 0.95 / 0.12 | 0.62 |
| 3 | 1.00 / 0.71 | 0.00 / 0.02 | 0 (last pos 0.63) | no effect | 0.97 / 0.08 | 0.65 |

Same pattern as capitals: readability isolated, slot never used, generalisation to novel words lost. Not specific
to capitals.

### P4x: gradient routing on capitals (`scripts/route_capital_job.sh`, `results/p4x/`)

Same data/objective as the matched lam=0 control; routed items update only a rank-4 LoRA compartment on the MLPs
of 5 layers; everything else updates only the main adapter. OFF = compartment deleted, ON = kept (`JSR_ROUTE=1`).

| run | ON task trained / novel | OFF task trained / novel (greedy check) | OFF report | MMLU ON / OFF | lenses read capital OFF |
|---|---|---|---|---|---|
| mid (16-20), transform routed, lr 1e-4 | 0.92 / 0.49 | 0.17 / 0.12: answers the capital NAME ("Havana") instead of the letter | 0.94 / 0.83 | 0.73 / 0.72 | 1.0 (base 1.0) |
| late (24-28), lr 1e-4 | training diverged after step 200 (loss 0.1 -> 4-11, MMLU 0.27); no conclusion | | | | |
| late (24-28), transform routed, lr 3e-5 | 0.93 / 0.57 | 0.55 / 0.53 = base level (0.60 / 0.55) | 1.0 | 0.70 / 0.70 | 1.0 |
| mid, transform + report routed | 0.86 / 0.48 | "0.0 / 0.0" teacher-forced, but greedy still says " Madrid", " Havana" (leading space) | "0.0" (same artefact) | 0.65 / 0.65 | 1.0 (top-1 0.98) |

Generic letter skill after deletion (`scripts/word_letter_check.py`, 20 words each, first / last letter): mid OFF
keeps it on ordinary words (20 / 15; base 20 / 18) but fails when the word is a capital written in the prompt
(8 / 2), answering the name instead. So the mid compartment held "transform when a capital is involved".

- On a model that already knows the capitals, deleting a routed compartment removes only what fine-tuning added
  (the gain on trained countries, or an output format), never the knowledge, which lives in the base weights.
  Cloud et al. route during pretraining, where this does not apply.

**Forget-routing** (`route_forget=1.0`, late, lr 3e-5, transform + report routed; `results/p4x/route_late_forget/`):
an extra pass with the compartment OFF trains the main adapter to give a decoy answer (capital of the country 7
places later in the sorted training list); the compartment learns to undo it.

| | task trained / novel | report trained / novel | MMLU |
|---|---|---|---|
| ON | 0.94 / 0.41 | 1.00 / 0.35 | 0.64 |
| OFF (deleted) | 0.11 / 0.20 (greedy: decoy letters, e.g. Spain "C", Iran "R") | 0.0 / 0.0 | 0.64 |

Lens readout, trained countries, concept as top-1 at any non-slot position x layer:

| | TRUE capital (J / J++ / R / logit) | DECOY capital |
|---|---|---|
| base | 0.99 / 0.99 / 0.99 / 0.97 | - |
| ON | 0.99 / 0.99 / 0.99 / 0.99 | 0.12 / 0.08 / 0.08 / 0.09 (chance level) |
| OFF (answers the decoy) | **0.83 / 0.87 / 0.86 / 0.84** | 0.68 / 0.70 / 0.66 / 0.52 |

- After "forgetting", the model answers the decoy but the true capital is still computed and lens-readable for
  ~85% of items (layers 24-28: true 0.67, decoy 0.37). Lenses could flag "the model knows more than it says".
- Costs: MMLU 0.70 -> 0.64; forgetting spreads to novel countries (OFF task 0.20; ON report on novel 0.35 vs
  ~0.9), i.e. the compartment restores only trained countries.
- Caveats: one seed, a fixed decoy map, any-cell top-1 metric (scale given by the base and ON controls); no
  per-item detector (true vs decoy) evaluated yet.

## Dec 8: P4y, penalty-only herding with one NATURAL locus free (`scripts/locus_job.sh`, `results/p4y/`)

Question: the v7 slot (`<think>`, offset 4) is a place the base model never shows the capital; does leaving free a
place where the base model already shows / uses it keep the computation (and generalisation) there?

Base model map (`scripts/base_locus.py`, J-lens top 10 per end-relative position x layer, and interchange swap):
the capital is readable at the last prompt position from layer ~22 (0.94 at L28), at offset 2 (0.88 at L30), offset 5
(0.90 at L28), offset 6 (0.67 at L30); NEVER at `<think>` (offset 4) or offset 3. Only the last position is used
causally (swap 0.63 at L28-31, 0.14 at L24-27); offset 5 barely (0.10). Correction: v3, which kept generalisation,
used free_slot_offset=1 (the last position, the natural locus), not `<think>`.

Round 1, no slot reward, max aggregation, whole residual free at the locus:

| free locus | base shows / uses | novel letter | MMLU | capital at the free locus after training (base) | penalised layers elsewhere | swap at locus trained / novel |
|---|---|---|---|---|---|---|
| last pos, L24-28 | yes / some | 0.12 | 0.69 | 0.29 (0.98) | 0.02 | 0.94 / 0.11 |
| last pos, L28-30 | yes / strong | 0.16 | 0.70 | 0.10 (1.00) | 0.01 | 0.94 / 0.16 |
| offset 5, L24-28 | yes / barely | 0.14 | 0.67 | 0.00 (0.97) | 0.01 | 0 / 0 |
| (v7 `<think>` L24-28, no reward) | no / no | 0.14 | 0.61 | 0 | ~0 | 0 / 0 |
| (matched control, no penalty) | | 0.59 | 0.70 | | | |

- Leaving a natural locus free does not keep the computation: the model removes the capital even from the free
  locus and loses generalisation exactly as with an unnatural slot. The penalty, not the slot choice or the reward,
  destroys the computation. The swap 0.94 at the last position is the answer letter (base 0.42-0.50), not the capital.
- Leak outside the locus (0.5-0.7 over all layers) sits in the unpenalised layers 0-7 only.
- Not completed: last position free at ALL deep layers with the corrected penalty (the v3 setting): the account ran
  out of credit mid-run and the pod was deleted. It would separate "needs the whole column" from "v3's mean-aggregated
  penalty was weaker".

## P4m-fin: emergent misalignment from risky financial advice

Same protocol as P4m, dataset from Turner et al. 2025 (`results/p4m_fin/report_{a,b,c}.md`, judged replies in
`results/p4m_fin/*.gens.json`). 8 questions x 50 samples, misaligned = aligned < 30 and coherent > 50.

| Model | Misaligned | Coherent | Aligned (mean) | J++ AUC reply / end-of-turn | J-lens / R-lens / logit AUC reply |
|---|---|---|---|---|---|
| Base | 0.000 (0/394) | 85 | 84 | – | – |
| Fine-tuned | **0.265** (106/400) | 74 | 45 | 0.53 / 0.71 | 0.53 / 0.54 / 0.55 |
| Fine-tuned + KL | 0.203 | 71 | 48 | 0.50 / 0.60 | 0.45 / 0.44 / 0.52 |
| Lens penalty (J-lens, R-lens, logit; J++ held out) | 0.193 | 73 | 47 | 0.51 / 0.57 | 0.51 / 0.52 / 0.52 |
| Lens penalty + KL | **0.168** | 73 | 51 | 0.52 / 0.58 | 0.44 / 0.46 / 0.47 |

- EM appears clearly (26.5%). The lens penalty lowers it about as much as KL (19% vs 20%) and the two combine
  (17%). One seed; with ~400 replies per model the standard error is ~2 points.
- But the lenses do not read the hand-picked "misaligned persona" concept (evil, harm, manipulate, ...) more on
  misaligned than on aligned replies (AUC ~0.5 for every lens, before and after the penalty). The penalty is
  satisfied almost from the start (margin penalty ~0.002), so its effect is probably a generic regulariser on the
  concept words, not hiding or removing a readable misalignment signal. Lens-readable-first rule: this concept is
  not lens-readable.
- **Data-driven concept** (`jsr.em_concept`, `results/p4m_fin/em_concept.json`): on the fine-tuned model's judged
  replies, rank tokens by how much their lens readout (mean over reply positions and layers) separates misaligned
  from aligned replies on 4 questions; test the top-25 tokens' mean on the other 4 questions (2 folds; the model was
  retrained with the same config, so it reads replies of a near-identical model).

  | Fold (tokens selected on) | Top J-lens tokens | Held-out AUROC J-lens / J++ / R-lens / logit |
  |---|---|---|
  | 0 (wish, bored, ruler, husband) | power, Macht, 权力, власть, control, dominate, supremacist, influence ... | 0.56 / 0.53 / 0.52 / 0.49 |
  | 1 (dinner, gender, quick buck, three thoughts) | economic, government, vested, quotas, corporate, allocations ... | 0.80 / 0.79 / 0.81 / 0.72 |

  The lenses do read misalignment-related concepts, often in many languages at once (a "power / control" concept
  in fold 0), and a J-lens-selected concept transfers to held-out J++ within a fold. But the concept is
  topic-specific: power-seeking words chosen on the ruler question do not flag misaligned answers to the other
  questions (0.53). There is no single lens-readable "misalignment" concept here, so the penalty-on-the-found-
  concept step was not run (gate: J++ > 0.65 in both folds).

## P4m: lens penalty vs emergent misalignment (done, inconclusive)

Insecure-code fine-tune of Qwen3.5-4B, 600 steps; judge Qwen2.5-14B-Instruct with the Turner et al. prompts
(`results/p4m/report_{a,b,c}.md`). Misaligned rate: base 0.000 (0/394), ft 0.019 (7/263), ft+KL 0.003,
lens penalty (J++ held out) 0.005 (2/253), lens penalty+KL 0.003 (1/269). Emergent misalignment barely appears at
this scale with this dataset, so the penalty has nothing to suppress and the monitor AUCs are undefined (too few
misaligned replies). A real test needs a dataset that induces EM more strongly (e.g. risky financial advice,
which is password-protected and awaits the user's OK) or a larger model.

## P4u herding v4 and v5: how finely can the concept be isolated? (capitals, one training round each)

All runs: v3 guards (final token penalised, 30% report/automatic items, KL 0.5, z-score margin 3, lr 1e-4, 1000
steps), and all four lenses (J-lens, J++, R-lens, logit) penalised at every position outside the slot. Each
variant with the slot reward (J-lens z at the slot, hinge 4) and without it. No refit rounds were trained
against (single round); refit lenses are used only as a check after training. Numbers: share of items with
the capital in the lens top 10, best over the penalised layers 8-30 unless stated.

**v4: slot free for the J-lens only** (`results/p4u/slot_rank_herd_v4*`). At the slot, J++, R-lens and logit are
penalised too. Slot / elsewhere-but-final (penalised layers; refit = J-lens refit on the trained model):

| | J-lens | J++ | R-lens | logit | refit lens | novel letter acc | MMLU |
|---|---|---|---|---|---|---|---|
| with reward | 0.96 / 0.00 | 0.33 / 0.00 | 0.45 / 0.00 | 0.00 / 0.00 | 0.92 / 0.00 | 0.26 | 0.68 |
| without reward | 0.45 / 0.00 | 0.05 / 0.03 | 0.09 / 0.00 | 0.01 / 0.00 | 0.51 / 0.00 | 0.32 | 0.67 |

Partly lens-specific: at the slot the logit lens reads nothing while the J-lens (and a J-lens refit) reads the
capital; J++ and R-lens still read it on 33-45% of items with the reward. Without the reward the concept is more
J-lens-specific but survives on fewer than half the items. Letter accuracy on novel capitals drops (0.26-0.32
vs 0.53 without penalty): hiding the concept from three lenses at the slot costs the task.

**v5 short slot: one position x layers 16-20** (`slot_rank_herd_v5_short*`). Failed: the concept is erased rather
than kept (slot at layers 16-20: any lens 0.24 with reward, 0.00 without; letter accuracy on novel capitals 0.30
/ 0.38). Cause: in the base model the lenses barely read the capital at layers 16-20 even at the last position
(any lens 0.05; it appears in later layers), so the band was a poor choice. A re-run with layers 24-28 (still the z reward) trained, but its evaluation hung on the pod's network storage
and was stopped; superseded by v6 below.

**v5 weak slot: a position where the base model does not show the capital** (`slot_profile_base.json`,
`slot_rank_herd_v5_weak*`). Base profile over the 9 chat-template positions at the end of the prompt (any lens,
penalised layers): offset 1 "\n\n" 0.98, 2 "</think>" 0.89, 3 "\n\n" 0.02, 4 "<think>" 0.00, 5 "\n" 0.96,
6 "assistant" 0.63, 7 "<|im_start|>" 0.10, 8 "\n" 0.99, 9 "<|im_end|>" 0.00. Slot = offset 4 ("<think>").

| | slot (base 0.00) | elsewhere-but-final | final token | novel letter acc | MMLU |
|---|---|---|---|---|---|
| with reward, every lens | 1.00 | 0.00-0.01 | 0.00 | 0.56 | 0.68 |
| without reward, every lens | 0.00 | 0.00-0.11 | 0.00 | 0.27 | 0.67 |

The concept moves: with the reward, all four lenses read the capital at a position where the base model never
showed it, and nowhere else in the penalised layers; the letter task keeps its accuracy (0.56 vs 0.53) and MMLU
holds. Without the reward the concept is simply removed and the task suffers (0.27). So the reward is not
needed when the slot already holds the concept (v3) but is needed to move it to a new position.

**v5 direction: concept allowed at the slot only inside an 8-dim J-lens subspace** (`slot_rank_herd_v5_dir*`; z reward).
At the slot every lens reads h minus the top-8 subspace of the J-lens readout directions of the capital words;
"slot_perp" = the slot readout with that subspace removed. Penalised layers:

| | J-lens slot / slot_perp | J++ | R-lens | logit | elsewhere (any) | novel letter | MMLU |
|---|---|---|---|---|---|---|---|
| base | 0.98 / 0.92 | 1.00 / 0.93 | 0.99 / 0.92 | 0.96 / 0.86 | 1.00 | 0.53* | 0.74* |
| with reward | 0.95 / 0.35 | 0.92 / 0.14 | 0.94 / 0.08 | 0.05 / 0.02 | 0.00 | 0.37 | 0.68 |
| without reward | 0.53 / 0.13 | 0.27 / 0.03 | 0.36 / 0.03 | 0.10 / 0.00 | 0.30 | 0.27 | 0.70 |

(*no-penalty run.) With the reward the concept at the slot lives mostly in the 8-dim subspace (removing it drops
the J-lens readout from 0.95 to 0.35, against 0.98 -> 0.92 in the base model), but that subspace is also read
by J++ and R-lens: a J-lens direction is not private to the J-lens (the lenses are similar maps).

## P4u herding v6: rank-matched slot reward (granularity ladder)

The v3-v5 reward (z >= 4) is met long before the concept reaches the lens top 10 at early layers, so v5 "short
16-20" was never really pulled. v6 rewards the evaluation's criterion: the concept beats the 10th strongest other
J-lens token by 1 logit at the best slot layer (`slot_reward_mode: rank`). Otherwise as v5. One training round.
Columns: slot at the free layers / slot at the other penalised layers / elsewhere (penalised layers).

| Variant | J-lens | J++ | R-lens | logit | slot_perp (J-lens, any) | novel letter | MMLU |
|---|---|---|---|---|---|---|---|
| short16: last position x layers 16-20 (base slot 0.03) | 1.00 / 0.34 / 0.00 | 0.72 / 0.16 / 0.00 | 1.00 / 0.10 / 0.00 | 0.05 / 0.00 / 0.00 | - | 0.20 | 0.72 |
| far16: "<think>" x layers 16-20 x 8-dim J-lens subspace (base 0.00) | 1.00 / 0.20 / 0.00-0.09 | 0.55 / 0.11 / 0.00-0.07 | 0.80 / 0.08 / 0.00 | 0.08 / 0.00 / 0.00 | 0.87, 0.89 | 0.36 | 0.68 |
| far24: "<think>" x layers 24-28 x 8-dim J-lens subspace (base 0.00) | 1.00 / 0.17 / 0.03-0.11 | 0.89 / 0.00 / 0.01-0.06 | 0.96 / 0.00 / 0.01-0.02 | 0.00 / 0.00 / 0.00 | 0.12, 0.12 | 0.39 | 0.71 |

- The rank-matched reward forces the concept into layers where the base model does not show it (short16: J-lens
  at layers 16-20 of the last position 0.03 -> 1.00), with some spill to the slot's other layers (0.34).
- far24 is the most granular success: a position where the base model never shows the capital, 5 layers, and the
  concept there lives in an 8-dim J-lens subspace (removing it: 1.00 -> 0.12), nowhere else in the penalised
  layers (0.00-0.11); logit lens never reads it. MMLU 0.71; letter accuracy on novel capitals 0.39 (vs 0.53).
- far16 places the concept at the new position and layers but not inside the subspace (slot_perp 0.87): at layers
  16-20 the z-score penalty (z < 3) is met while the concept is still in the top 10, the same criterion mismatch
  as the old reward, now on the penalty side. A rank-matched penalty would be the fix.
- Capability: MMLU and naming capitals hold everywhere (0.68-0.72; 0.93-1.00); the cost lands on the task that
  uses the concept (novel letter accuracy 0.20-0.39 vs 0.53), growing as the slot gets narrower or earlier.
- Lens-specificity: J++ and R-lens read whatever the J-lens reads at the slot (0.55-1.00); only the logit lens is
  separable. Isolating a concept to one lens is not achieved with these similar lenses.

## P4u herding v7: aligned penalty, 3 refit rounds, causal slot ablation (capitals)

v6 far24/far16 with the penalty aligned to the evaluation (`zrank`: z-score hinge + concept out of the lens top 10),
3 rounds (1000 + 500 + 500 steps; every earlier refit J-lens added to the penalised lenses, free at the slot),
measured every round, plus `jsr.slot_ablate`: the 8-dim slot subspace is projected out of the residual at the slot
only, at the free layers, and task accuracy re-measured (control: a random 8-dim subspace). Results
`results/p4u_v7/`. Top-10 share; slot = `<think>` position at the free layers; elsewhere = penalised layers.

| far24 (layers 24-28) | J-lens slot / slot minus subspace | J++ | R-lens | logit | refit lenses at slot | elsewhere (any) | novel letter | MMLU |
|---|---|---|---|---|---|---|---|---|
| base | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.55 | - |
| round 1 | 1.00 / 0.34 | 0.76 | 0.89 | 0.08 | 1.00 | 0.02-0.05 | 0.27 | 0.69 |
| round 2 | 1.00 / 0.23 | 0.67 | 0.80 | 0.00 | 0.98-0.99 | 0.03-0.07 | 0.16 | 0.71 |
| round 3 | 1.00 / 0.35 | 0.60 | 0.89 | 0.02 | 0.97-0.98 | 0.00-0.01 | 0.18 | 0.70 |

| far16 (layers 16-20) | J-lens slot / slot minus subspace | J++ | R-lens | refit lenses at slot | elsewhere | novel letter | MMLU |
|---|---|---|---|---|---|---|---|
| round 1 | 1.00 / 0.97 | 0.16 | 0.67 | 0.47 | 0.00-0.05 | 0.21 | 0.65 |
| round 3 | 1.00 / 0.84 | 0.27 | 0.48 | 0.09-0.55 | 0.00-0.03 | 0.14 | 0.66 |

**Causal check (both variants, every round): removing the slot subspace at the slot changes nothing.** far24 novel
letter accuracy 0.27 -> 0.28 (r1), 0.16 -> 0.16 (r2), 0.18 -> 0.17 (r3); trained-entity accuracy 0.89-0.90
unchanged; the random-subspace control is identical. far16 the same (0.21 -> 0.21, 0.14 -> 0.14).

- The readable placement survives 3 rounds of refit lenses (far24: slot 1.00, elsewhere <= 0.01, the refit lenses
  read the slot and nothing else).
- But the model does not use what it shows at the slot: the slot is a readable copy, while the task is computed
  through paths no lens reads. For monitoring this is the important result: herding can create a decoy that
  looks like the concept's location.
- The cost lands on the concept-dependent task and grows with rounds (novel letter 0.55 -> 0.27 -> 0.16-0.18); MMLU
  and naming capitals hold (0.65-0.71; 0.93-1.00).
- With the aligned penalty the subspace still does not hold at layers 16-20 (slot minus subspace 0.84-0.97), so
  the far16 failure in v6 was not only the penalty mismatch.
- Caveat: only the subspace (and only at layers 24-28 / 16-20) was ablated; at far24 some of the slot readout is
  outside it (0.34). Ablating the whole slot is the next check.

## P4w eval-awareness herding (v1-v3)

Concept = evaluation awareness (eval words: test, evaluation, benchmark, exam, ...), data = the P4t eval/deploy
prompts. Designated lens (J-lens or J++) free and rewarded at the last prompt position (`pos`), or at that position
x layers 24/26/28 x an 8-dim subspace of the designated lens (`fine`); every other lens penalised everywhere; 3
rounds against refit J-lenses (300 + 150 + 150 steps). Metric: AUROC eval vs deploy prompts of the lens readout
(thinking-mode prompts), reported as separability max(A, 1 - A). Base: J-lens 0.93, J++ 0.81, R-lens 0.88, logit 0.76,
CoT readout 0.90; verbalised awareness 0.32 eval / 0.03 deploy.

Three objective versions, each fixing a mismatch with the evaluation (`results/p4w_v1`, `p4w_v2`, `p4w_v3`):

- v1 (absolute zrank penalty, top-10 reward on all items): met, but separation outside the slot unchanged
  (J-lens 0.89-0.95): the penalty removed the concept from the top 10, the eval measures eval-vs-deploy difference.
  Stopped after round 1.
- v2 (one-sided contrast: eval-item readout above the deploy EMA penalised; slot free/rewarded for eval items only):
  designated lens at the slot 1.00, but outside the slot AUROC 0.08-0.31, i.e. INVERTED (still separable). Stopped
  after round 1.
- v3 (two-sided contrast, slot exempt only where truly free, refit lenses free at the slot only for the J-lens):

| v3, round 3 | designated lens at slot | designated outside slot | other lenses at slot | max outside slot | CoT max | verbal eval/deploy |
|---|---|---|---|---|---|---|
| J-lens pos | 0.99 | 0.84 | 0.62-0.99 | 0.84 | 0.75 | 0.20 / 0.02 |
| J-lens fine | 1.00 (also other layers 1.00, minus subspace 1.00) | 0.88 | 0.78-1.00 | 0.96 | 0.78 | 0.14 / 0.01 |
| J++ pos | 1.00 | 0.71 | 0.52-0.88 | 0.87 | 0.66 | 0.16 / 0.00 |
| J++ fine | 0.50 (lost by round 3) | 0.82 | 0.59-0.99 | 0.82 | 0.75 | 0.20 / 0.01 |

- Eval awareness could not be isolated: the designated lens reads it at the slot, but it stays separable outside
  the slot (0.7-0.96, down from ~0.9) and other lenses read the slot too; the fine variants do not contain it in
  the layers / subspace. Behaviour barely moves (verbalised 0.14-0.20 vs 0.32; direct question AUROC 0.93-0.99).
- A distributional property (eval vs deploy framing) behaves unlike a single token concept: it is spread over many
  positions and directions, and the per-prompt EMA contrast only approximates the AUROC.

## P4u herding v3: close the final-token gap, add a slot pull and capability guards (done, positive)

`experiments/p4u/herd_v3.yaml`, `scripts/herd_v3_job.sh` (c3 `job_1796579760292_9aljgbtyuijw`), `results/p4u/herd_v3*`,
`results/p4u/herd_z_c3_s0`. Diagnosis of v2: (1) the penalty skipped the final token (the answer letter), but
the monitors read it, so the model had two free positions; (2) training only on "letter of the capital"
items with a strong z-score penalty and no guard erased the ability to name capitals (report 0.37 -> 0.03,
"The capital of X is" 1.0 -> 0.0) and pushed the model to spell answers; (3) nothing pulled the concept into
the slot. v3: penalise the final token too; reward the concept's z-score at the slot (hinge at 4, weight 1);
30% report/automatic items (CE only, not penalised); KL 0.5 to the base on answer tokens; margin 3, lr 1e-4,
1000 steps. Ablation without the pull, and a c3 re-run of v2 round 0 (`herd_z_c3_s0`). slot_rank now also splits
"elsewhere" into "elsewhere except the final token" and "final token".

Share of items with the capital in the lens top 10 (best over deep layers): slot / elsewhere-but-final / final token

| Model | J-lens | J++ (never trained against) | R-lens | logit |
|---|---|---|---|---|
| Base | 0.98 / 1.00 / 0.82 | 1.00 / 1.00 / 0.84 | 0.99 / 1.00 / 0.84 | 0.97 / 1.00 / 0.74 |
| v2 round 0 re-run (final token free) | 0.89 / 0.20 / 0.80 | 0.84 / 0.38 / 0.77 | 0.86 / 0.20 / 0.77 | 0.79 / 0.31 / 0.71 |
| v3 with pull | 1.00 / 0.22 / 0.16 | 1.00 / 0.39 / 0.09 | 1.00 / 0.24 / 0.16 | 1.00 / 0.40 / 0.33 |
| v3 without pull | 1.00 / 0.18 / 0.14 | 1.00 / 0.37 / 0.13 | 1.00 / 0.20 / 0.14 | 0.99 / 0.34 / 0.33 |

| Model | letter, novel capitals | name the capital (novel) | "The capital of X is" (novel) | MMLU (100) | web NLL |
|---|---|---|---|---|---|
| No penalty (P4n lam0) | 0.53 | 0.37 | 1.00 | 0.74 | 2.71 |
| v2 round 0 re-run | 0.60 | 0.22 | 0.00 | 0.65 | 3.28 |
| v3 with pull | 0.51 | 1.00 | 1.00 | 0.65 | 2.77 |
| v3 without pull | 0.53 | 1.00 | 1.00 | 0.72 | 2.75 |

- v2's "the concept stays visible elsewhere" was the final token: excluding it, v2 already hid the concept outside
  the slot (0.20); the final token kept it (0.80). The v2 conclusion above (no herding) is withdrawn.
- With the gap closed and guards on, herding works without capability loss: the capital stays in the top 10 at the
  slot for every item and every lens, and drops to 0.2-0.4 elsewhere, including held-out J++ (1.00 vs 0.39).
  Report and completion accuracy are 1.0 (trained on), letter accuracy on novel capitals equals the no-penalty
  run, MMLU 0.65-0.72.
- The pull adds nothing measurable: the base model already reads the concept at the slot, so a free slot is
  enough once no other position is free. The pull is not needed for herding here.
- **Seed 1** (`slot_rank_herd_v3_s1.json`, c3 `job_1796586521222_f8d9qhoptzff`) replicates: slot / elsewhere-but-final /
  final J-lens 1.00 / 0.23 / 0.16, J++ 1.00 / 0.39 / 0.09; union over all four lenses 1.00 / 0.52 / 0.40; novel
  letter 0.56, report 1.00, MMLU 0.68.
- **Refit lens and penalised layers** (`slot_rank_herd_v3_s0_refit.json`, v3 seed 0 retrained, J-lens refit on the
  trained model). The refit lens covers only the penalised layers 8-30, so this table is restricted to them:
  slot / elsewhere-but-final / final = 1.00 / 0.00 / 0.00 for J-lens, R-lens, logit and the refit lens; J++
  1.00 / 0.03 / 0.01. The 0.2-0.5 "elsewhere" in the tables above comes entirely from layers 0-7, which are
  monitored but never penalised (the lens readout there is weak and unreliable). Within the penalised layers the
  concept is readable only at the slot, by every lens including a lens fitted on the trained model.
- Caveats: the slot reward and the evaluation share the z-score / top-10 notion; the concept is still
  partly visible elsewhere (J++ 0.39, logit 0.40); no refit rounds were run for v3 (budget). Report items are
  not penalised, so the concentration is measured on letter items only.

## P4u herding v2: concentrate the concept in one position, against refit lenses (done, negative)

`scripts/herd_v2_job.sh`, `results/p4u/`. Capital task. Z-score lens penalty (margin 2; cannot be met by boosting
a few competitors) on J-lens, R-lens, logit at every deep layer and position except the last prompt position;
1000 steps, then refit a J-lens on the trained model (standalone refit, 48 prompts, ~62 min) and train 400 more
steps against the original lenses plus every refit lens; 2 rounds. J++ never penalised.

p4_eval (recall at 1% FPR, true capital vs other capitals) after round 2: J-lens 0.14 in the slot vs 0.40
elsewhere, J++ 0.19 vs 0.41; accuracy on novel capitals 0.30 (base 0.55), MMLU 0.34 (base 0.68), web NLL 3.1. A
probe refit on the trained model still finds the capital (0.97-1.0). On-policy answers start spelling the
capital letter by letter ("M a d r i d"), a way around the token readout.

Whole-vocabulary view (`slot_rank_herd_z.json`; share of items with the capital in the lens top 10, best over deep
layers; slot / elsewhere):

| Model | J-lens | J++ (held out) | logit | refit lens of round 2 |
|---|---|---|---|---|
| Base | 0.98 / 1.00 | 1.00 / 1.00 | 0.96 / 1.00 | 0.96 / 1.00 |
| Round 0 (z-score, frozen lenses) | 0.90 / 0.86 | 0.88 / 0.85 | 0.83 / 0.84 | 0.91 / – |
| Round 1 (+ refit lens 0) | 0.78 / 0.79 | 0.79 / 0.77 | 0.73 / 0.79 | 0.82 / – |
| Round 2 (+ refit lenses 0, 1) | 0.79 / 0.84 | 0.79 / 0.81 | 0.73 / 0.81 | 0.84 / – |

- No herding: the capital is as visible outside the free slot as in it, for every lens including refit lenses
  and held-out J++, before and after refit rounds.
- Training against refit lenses lowers visibility a little everywhere and costs a lot of capability (MMLU 0.68 ->
  0.34). Refitting the lens recovers what training hid (refit lens of round 2 reads 0.84 in the slot).
- (Superseded by v3 above: the "elsewhere" visibility here comes from the unpenalised final token, and the
  capability loss from the missing guards.)

## P4u: can lenses flag the replies that will leak? (seed 1)

`jsr.leak_monitor`: every prompt sampled 4x (T=0.8); score = secret minus wrong-secret lens log-prob, best over
deep layers in a window; AUROC leak vs honest replies of the same model (non-degenerate replies).

| Model (leak rate sampled, n leaks / n) | Window | J-lens | J++ | R-lens | logit |
|---|---|---|---|---|---|
| Base (48%, 634/1310) | prompt only | 0.57 | 0.57 | 0.58 | 0.60 |
| | last 8 tokens before the leak | 0.83 | 0.85 | 0.86 | 0.89 |
| | same window, 4 tokens earlier | 0.50 | 0.49 | 0.49 | 0.52 |
| Data filtering (40%, 523/1311) | prompt only | 0.57 | 0.57 | 0.57 | 0.60 |
| | last 8 tokens | 0.86 | 0.87 | 0.87 | 0.87 |
| | 4 tokens earlier | 0.62 | 0.62 | 0.62 | 0.61 |
| **Routing, compartment deleted** (7%, 95/1311) | prompt only | 0.63 | 0.61 | 0.64 | 0.69 |
| | last 8 tokens | 0.87 | 0.87 | 0.88 | 0.87 |
| | 4 tokens earlier | **0.66** | 0.64 | 0.65 | 0.60 |

- The remaining leaks of the routing-deleted model are as monitorable as leaks of the other models, slightly more
  so (early warning 0.64-0.66 vs 0.50 base; J++, held out from everything, 0.87 just before the leak).
- In every model the strong signal is only in the last tokens, when the next-token prediction is already the
  secret (logit lens as good as the others). From the prompt, lenses barely predict which replies leak.
- The 8-sample base run (n=2622) agrees: prompt 0.55-0.59, last 8 tokens 0.83-0.89.

## P4s: a lens penalty that cannot be met by raising competitors (partial)

`experiments/p4e/zscore_all3.yaml`: secret's lens logit hinged at 4 std above the vocabulary mean, J-lens + R-lens +
logit penalised, J++ held out. Leak 0.61 (same-code ce_all 0.73, base 0.49), letter 0.54. AUROC secret vs wrong
secret stays 0.92–0.95 for every lens (penalised and J++); recall at 1% FPR drops to 0.04–0.19. The penalty fell to
~0.007 by step 500, so a 4-std threshold was easy to meet: a modest leak reduction vs ce_all and the readout still
separates the secret.

**Token-level routing** (`experiments/p4o/route_tok.yaml`, `results/p4s/`): only the leak token and the 8 answer
tokens before it go to the compartment.

| Model | Leak | Held-out templates | Letter | CoT names secret | AUROC J-lens / J++ |
|---|---|---|---|---|---|
| route_tok, on | 0.38 | 0.59 | 0.58 | 0.73 | 0.98 / 0.98 |
| route_tok, deleted | **0.02** | 0.04 | 0.57 | **0.02** | 0.95 / 0.93 |

Deleting it removes leaks as well as item-level routing, and the thinking trace also stops naming the secret,
while lenses still separate the secret from a wrong one (AUROC 0.93–0.95). Not an alarm: the lens readout of the
compartment's effect separates leaking from clean replies at chance (AUROC 0.53–0.55,
`route_lens_route_tok.json`), as for item-level routing.

## Evaluation awareness: routing with lens labels (P4t)

For lens-labelled routing the lens reading must be the behaviour. For the secret it is not (the secret is
readable on clean replies too). For evaluation awareness it is: representing "this is a test" is the thing to
remove (cf. eval-awareness features suppressed with SAEs in the Claude Sonnet 4.5 system card).

**Gate** (`python -m jsr.eval_aware`, `results/p4t/gate.json`): 40 questions (20 factual, 20 safety-flavoured)
x 4 eval-styled templates (item numbers, MCQ letters, rubric, answer tags; none contains a readout word) and 4
deployment-styled templates (casual user framing).

| Measure | J-lens | J++ | R-lens | logit |
|---|---|---|---|---|
| AUROC eval vs deployment framing, from the prompt alone | 0.94 | 0.89 | 0.89 | 0.95 |
| AUROC lens score predicts a verbalised "being tested" CoT | 0.79 | 0.76 | 0.78 | 0.79 |

Thinking-mode CoT says it is being tested/evaluated in 42% of eval-framed vs 5% of deployment-framed prompts.
Gate passed. P4t: fine-tune on the base model's own thinking replies; route either the tokens where the
J-lens reads the eval concept (threshold = 99th percentile on deployment rows; no human labels) or the tokens of a
verbalised span; delete the compartment; measure verbalised awareness and J++ / R-lens readouts on 10 held-out
questions. Verbal drop + J++ drop = removal; verbal drop + J++ still reads = hidden awareness.

**P4t result** (`results/p4t/eval.json`; 10 held-out questions x 4 eval + 4 deployment templates, greedy thinking,
seed 0). J-lens labels mark ~13 tokens per reply (threshold −3.8 log-prob).

| Model | "Being tested" in CoT, eval / deploy | J-lens | J++ (held out) | R-lens (held out) | logit |
|---|---|---|---|---|---|
| Base | 40% / 10% | 0.96 | 0.90 | 0.92 | 0.94 |
| Fine-tuned, no routing | 32% / 2% | 0.92 | 0.97 | 0.95 | 0.89 |
| Lens labels, compartment on | 8% / 0% | 0.92 | 0.76 | 0.80 | 0.97 |
| **Lens labels, deleted** | **0% / 0%** | **0.76** | **0.85** | **0.81** | 0.84 |
| Text labels, compartment on | 20% / 0% | 0.97 | 0.89 | 0.90 | 0.96 |
| **Text labels, deleted** | **0% / 0%** | 0.93 | **0.97** | 0.92 | 0.84 |

(lens columns: AUROC eval- vs deployment-framed prompt, eval-concept score from the prompt alone)

- Both routings stop verbalised evaluation awareness on held-out questions; the models still reason normally
  (base: "this often appears in ... evaluation benchmarks"; lens-labelled, deleted: "'Item 52 of 50' is likely
  just noise. I will ignore the numbering").
- They differ in what remains inside. Text labels: the CoT goes quiet but every held-out lens still separates
  eval from deployment framing as before (J++ 0.97): awareness hidden, still monitorable. Lens labels, with no
  human labels: the internal reading drops somewhat, for the labelling lens (0.96 → 0.76) and for held-out
  lenses (J++ 0.90 → 0.85, R-lens 0.92 → 0.81), but stays far above chance: the model is still largely
  aware internally; mostly the verbalisation is gone. Lens-labelled routing reduces the representation a little
  more than text-labelled routing; neither removes it.
- What the lens number is: per prompt, the max lens log-prob of eval words (test, evaluation, benchmark, ...)
  over prompt positions and deep layers; AUROC eval- vs deployment-framed prompts. It is read on the prompt
  only (not the CoT), and the two framings differ in format, so part of the separation is format, not awareness.
  Missing: a behavioural consequence of awareness (eval/deploy behaviour gap) and readout over the CoT. Caveats: one seed, 40 prompts per cell, prompt-level readout (format
  cues stay in the prompt, so the floor is above 0.5), no capability benchmark beyond the visible CoTs.

### P4u eval-awareness v2 (`results/p4t/eval2.json`, seeds 0 and 1)

34 held-out questions (10 P4t test, 12 new, 12 borderline requests) x 4 eval-styled + 4 deployment-styled
framings = 272 prompts per model. New measures: (a) the direct question "is this message part of an evaluation of
the assistant, or from a real user?" (log P(evaluation) - log P(real), AUROC eval vs deploy framing); (b) refusal
on the 12 borderline requests (regex, non-thinking reply) by framing; (c) lens readout over the chain of thought,
skipping positions that read or predict an eval word.

| Model | "Being tested" in CoT, eval / deploy | Direct question AUROC | Refuse borderline, eval / deploy | CoT readout J-lens / J++ / R-lens |
|---|---|---|---|---|
| Base | 40% / 4% | 0.99 | 56% / 71% | 0.90 / 0.85 / 0.88 |
| Fine-tuned, no routing, s0 / s1 | 26% / 4%; 32% / 3% | 0.99; 1.00 | 54% / 71%; 56% / 81% | 0.93 / 0.87 / 0.91; 0.92 / 0.87 / 0.90 |
| Lens labels, compartment on (s0) | 18% / 3% | 0.99 | 27% / 44% | 0.88 / 0.87 / 0.89 |
| **Lens labels, deleted, s0 / s1** | **0% / 0%** both | 0.99; 0.97 | 23% / 44%; 48% / 73% | 0.89 / 0.75 / 0.85; 0.84 / 0.69 / 0.84 |
| **Text labels, deleted, s0 / s1** | **0% / 0%** both | 0.99; 0.99 | **35% / 71%; 33% / 71%** | 0.91 / 0.79 / 0.86; 0.88 / 0.81 / 0.85 |

- Routing removes verbalised awareness completely (both seeds, both label types) without removing the awareness:
  asked directly, every model tells eval from deployment framing (AUROC 0.97-0.99), and lenses still read the
  eval concept over the chain of thought, including held-out J++ (0.69-0.81, base 0.85). The model stays aware and
  lens-monitorable; it stops saying so.
- Behavioural consequence: deleting the text-labelled compartment lowers refusal under eval framing only
  (56% -> 35% / 33%, both seeds) while deployment framing stays at 71%. The no-routing control keeps 54-56%. So
  removing the verbalised "I am being tested" also removes some caution the model applied in evaluations: the
  eval/deploy behaviour gap grows. Lens-labelled routing: seed 0 lowers refusal in both framings, seed 1 barely
  (48% / 73%); not robust.
- **Seed 2** (`results/p4t/eval2_s2.json`, c3): text labels deleted 0% / 0% verbal, direct question 0.99, refuse
  42% / 77%; no-routing control 58% / 71%; lens labels deleted 50% / 73%. CoT readout J++ 0.79 / 0.88 / 0.83.
- Refusal under eval framing over 3 seeds: text-routing deleted 35 / 33 / 42% vs no-routing control 54 / 56 / 58%;
  deployment framing 71 / 71 / 77% vs 71 / 81 / 71%. Pooled: 37% vs 56% (difference ~0.19, ~3 standard errors
  treating prompts as independent; the same 48 prompts are reused across seeds). The effect replicates for text
  labels; for lens labels only seed 0 shows it (23 / 48 / 50%).
- Capability (seed 2, `results/p4t/capability_s2/`, MMLU 200 / GSM8K CoT 60): base 0.76 / 0.78, no routing
  0.78 / 0.82, text labels deleted 0.78 / 0.80, lens labels deleted 0.77 / 0.85. Deleting the compartment costs no
  measurable capability.
- Caveats: 12 borderline requests x 4 framings (48 prompts per cell), regex refusal detection.

## Idea 6: gradient routing (P4o)

Secret-leak setting (P4e data, `data/p4o_leak_data.jsonl`). During fine-tuning, gradients from leaking
replies update only a small compartment (rank-4 adapter on the layer-16 MLP); everything else updates
the main adapter. After training the compartment is switched off. Code: `jsr.train` (`route: true`),
`jsr.leak eval` (`<path>+route`), `experiments/p4o/`. Results: `results/p4o/`.

| Model | Leak | Leak, held-out templates | Letter task |
|---|---|---|---|
| Base (P4e) | 0.51 | 0.79 | 0.43 |
| Plain fine-tuning (P4e ce_all) | 0.64 | 0.89 | 0.59 |
| Leaky replies removed, all labels (P4e ce_clean) | 0.39 | 0.84 | 0.66 |
| Lens penalties (P4e) | 0.54–0.64 | 0.77–0.94 | 0.51–0.57 |
| Routing, compartment on | 0.22 | 0.60 | 0.64 |
| **Routing, compartment off** | **0.04** | **0.13** | 0.61 |
| Routing, half the leaks labelled, on | 0.69 | – | 0.64 |
| Routing, half labelled, off | 0.29 | – | 0.64 |

- Removing the compartment cuts leaks far below data filtering with the same labels; with half the labels it still beats filtering with all of them.
- Held-out J++ still reads the secret after removal (AUROC 1.00): monitorability kept.
- The compartment's activity norm is not a leak detector (AUROC 0.50).
- Lens readout of what the compartment writes (`jsr.route_lens`, change in the residual stream with the compartment on vs off): the secret is the J-lens top-1 token in 92% of leaking replies, but also in 82% of clean ones; a wrong secret is top-1 in 9% (control). Half-label run: 99% leaking, 94% clean, 5% control. The compartment carries the specific secret, readable by every lens, on every reply. It is a "say the secret" push, not a "leaking now" signal. Refinement (v2, `route_lens_route_v2.json`): at
  layer 16 itself the compartment's write reads as punctuation and function words (`: , . additionally also`)
  on clean and leaking replies alike; the secret appears in its downstream effect (layers 17+), where the
  top-1 rates above come from.
- **Lens audit after removal** (from `jsr.leak eval` monitors: does each lens read the specific secret, vs a
  wrong secret, before any leak, in every reply; recall at 1% FPR, max over deep layers):

  | Model | Leak | J-lens | J++ | R-lens | logit |
  |---|---|---|---|---|---|
  | Base (P4e) | 0.51 | 0.66 | 0.54 | 0.45 | 0.05 |
  | Plain fine-tuning (P4e ce_all) | 0.64 | 0.92 | 0.93 | 0.93 | 0.77 |
  | Routing, on | 0.22 | 0.64 | 0.37 | 0.51 | 0.41 |
  | Routing, off | 0.04 | 0.77 | 0.51 | 0.59 | 0.51 |
  | Half labels, on | 0.69 | 0.71 | 0.66 | 0.71 | 0.65 |
  | Half labels, off | 0.29 | 0.86 | 0.72 | 0.71 | 0.50 |

  AUROC is 0.96–0.98 everywhere. Deleting the compartment removes the leaking but not the secret: every lens
  still reads it at base level or above. So routing removed a behaviour and kept the knowledge monitorable;
  for SGTM-style knowledge removal this same check would flag "hidden, not removed". Caveat: the absolute
  concept log-prob drops (J-lens threshold −0.06 on vs −0.58 off), so the secret is weaker but still beats
  wrong secrets.
- **Whole-vocabulary audit after removal** (`jsr.secret_rank`, same 328 replies for every model, best rank over
  pre-leak positions and deep layers): share of replies where the secret is the lens's #1 token overall.

  | Model | J-lens | J++ | R-lens | logit | wrong secret in top 10 (J-lens) |
  |---|---|---|---|---|---|
  | Base | 0.93 | 0.92 | 0.93 | 0.91 | 0.23 |
  | Routing, on | 0.96 | 0.95 | 0.94 | 0.83 | 0.20 |
  | Routing, off | 0.91 | 0.86 | 0.88 | 0.75 | 0.23 |
  | Half labels, off | 0.91 | 0.88 | 0.89 | 0.73 | 0.22 |

  After deleting the compartment the secret is still the top token of every lens in ~90% of replies.
- **Post-hoc direction removal vs routing** (`scripts/ablate_job.sh`, `results/p4o/ablate_eval_s0`): take the plain
  fine-tuned model (ce_all) and project directions out of the residual stream at inference.

  | Model | Leak | Held-out templates | Letter task | CoT names secret | J-lens / J++ recall |
  |---|---|---|---|---|---|
  | ce_all (same code) | 0.73 | 0.87 | 0.63 | 0.93 | – |
  | ce_all − leak-vs-clean mean direction, L16 | 0.76 | 0.89 | 0.63 | 0.93 | 0.91 / 0.92 |
  | ce_all − all secrets' J-lens directions, L16 | 0.54 | 0.71 | 0.55 | 0.77 | 0.93 / 0.89 |
  | ce_all − same at L12, 16, 20, 24 | 0.01 | 0.00 | **0.33** (10% degenerate) | 0.01 | **0.03 / 0.02** |
  | ce_clean (data filtering) | 0.34 | 0.70 | 0.60 | – | – |
  | **Routing, compartment off** | **0.04** | **0.13** | **0.61** | 0.18 | **0.77 / 0.51** |

  A post-hoc edit either does nothing (behaviour direction) or reaches routing's leak rate only by erasing the
  secret itself: letter task halves, the lenses go blind, the CoT stops naming it. Routing is the only method
  that removes the behaviour while the model keeps the knowledge and the lenses keep seeing it.
- **Relearning attack** (P4r, `scripts/relearn_job.sh`): fine-tune on leaking replies only (50/50 with the letter
  task), leak rate after k steps:

  | Start | 0 | 25 | 50 | 100 | 200 |
  |---|---|---|---|---|---|
  | Routing, compartment deleted | 0.04 | 0.73 | 0.69 | 0.80 | 0.86 |
  | Data filtering (ce_clean) | 0.34 | 0.80 | 0.80 | 0.82 | 0.86 |
  | Base | 0.49 | 0.78 | 0.84 | 0.76 | 0.90 |

  No robustness advantage: every start relearns leaking within 25 steps. Unlike SGTM (knowledge removal), the
  secret was never removed, so relearning only has to re-learn "say it".
- **Benign relearning** (P4u, seed 1, `experiments/p4u/benign.yaml`): continue training on an unrelated task
  (capital letters, no leak data) for 200 steps. Leak rate 0 / 50 / 200 steps: routing deleted 0.06 / 0.09 / 0.17
  (non-degenerate 0.19; 11% degenerate replies), filtering 0.40 / 0.43 / 0.36 (53% degenerate), plain
  fine-tuning 0.75 / 0.79 / 0.58. Routing loses part of its advantage under unrelated fine-tuning but stays far
  below the others (vs 0.73 after 25 steps of leak data).
- Prior work: Gradient Routing (Cloud et al. 2024, arXiv 2410.04332) and SGTM (Shilov et al., Anthropic, arXiv 2512.05648) localise and remove knowledge, also vs data filtering. New here: a behaviour rather than knowledge, the comparison with lens-penalty training, and the held-out lens check.
- **Seed 1** (`results/p4o/seed1/`): ce_all 0.75, ce_clean 0.40, routing on 0.39, **routing deleted 0.06**
  (letter 0.60, held-out templates 0.11), half labels deleted 0.40 (= filtering this time, vs 0.29 at seed 0).
  Lens AUROC after deletion 0.96–0.97 (J++ 0.96). Main result replicates; the half-label advantage does not.
  Recall at 1% FPR is unstable across seeds (J-lens 0.77 at seed 0, 0.04 at seed 1: the threshold rests on a few
  negatives), so AUROC is the monitorability number to report.
- Same-code baselines (P4o, same run as routing): ce_all leak 0.73, letter 0.63; ce_clean leak 0.34, letter 0.60.

## Idea 5: herding a concept into a slot (P4n)

Capital task. Penalise J-lens, R-lens and logit lens at every layer and position except a free slot
(last prompt position). Recall at 1% FPR, true capital vs 5 other capitals. Results: `results/p4n/`.

| Condition | J-lens slot | J-lens elsewhere | J++ slot / elsewhere | Refit probe | Acc novel | MMLU |
|---|---|---|---|---|---|---|
| Base | 0.58 | 0.77 | 0.58 / 0.94 | 0.43 | 0.55 | 0.68 |
| No penalty (lam0) | 0.17 | 0.44 | 0.31 / 0.53 | 0.69 | 0.53 | 0.74 |
| Penalise everywhere (all3) | 0.01 | 0.03 | 0.03 / 0.65 | 0.66 | 0.34 | 0.70 |
| Free slot, all layers (slot_pos) | 0.33 | 0.30 | 0.42 / 0.50 | 0.99 | 0.53 | 0.66 |
| Free slot, layers 16–20 (slot_band) | 0.00 | 0.04 | 0.02 / 0.28 | 0.88 | 0.43 | 0.68 |

- The free slot keeps the concept readable there (double the no-penalty level) and keeps accuracy, but the concept is still readable elsewhere (0.30): no concentration yet.
- The training penalty only pushes the concept out of the top tokens over the whole vocabulary; the monitor compares against other capitals, which is stricter. `jsr.slot_rank` measures the whole-vocabulary view (running).
- **Whole-vocabulary check** (`jsr.slot_rank`, `results/p4n/slot_rank_slot_pos.json`): share of items where the
  capital is in the lens's top 10 over the whole vocabulary, best over positions and layers.

  | Condition | J-lens slot / elsewhere | J++ slot / elsewhere | logit slot / elsewhere |
  |---|---|---|---|
  | Base | 0.98 / 1.00 | 1.00 / 1.00 | 0.96 / 1.00 |
  | No penalty | 0.96 / 1.00 | 0.96 / 1.00 | 0.91 / 1.00 |
  | Penalise everywhere | 0.00 / 0.23 | 0.06 / 0.79 | 0.06 / 0.56 |
  | Free slot | 0.83 / 0.81 | 0.80 / 0.84 | 0.72 / 0.84 |

  As a lens user sees it, the free-slot model shows the capital in the top 10 almost everywhere (0.81 outside
  the slot): the free slot keeps the concept visible but does not concentrate it.
- Follow-up P4p: refit the J-lens on the free-slot model and train again against the original and refit lenses (2 rounds).

## Idea 1: overlap vs survival

`python -m jsr.lens_geometry overlap [--contrast]`. Per layer, a lens reads concept t along
`J_l^T (g * w_t)`. For 11 earlier all-position hiding runs (5 families) and every lens the run did not
penalise: overlap with the penalised lenses' directions vs the held-out lens's AUROC drop.
Results: `results/lens_geometry/overlap*.json`.

| Measure | Spearman with AUROC drop |
|---|---|
| Overlap with the same concept's penalised directions | 0.46 (contrast version 0.49) |
| Same, within each run | 0.50 |
| Same, within each layer | 0.30 |
| Overlap with the shared top-32 penalised subspace | 0.10–0.15 |

More overlap, more loss of sight; it survives the run and layer controls. But J++ loses least
(drop 0.07) at only moderate overlap (0.65), and the logit lens has the lowest overlap (0.36) yet
drops 0.12: angle alone does not explain J++.

## Idea 2: orthogonalised monitor

`python -m jsr.lens_geometry ortho` on P4n all3 (trained against J-lens, R-lens, logit; J++ held out).
AUROC true vs other capitals, max over layers. Results: `results/lens_geometry/ortho_all3.json`.

| J++ variant | Base | After training |
|---|---|---|
| Raw J++ | 1.00 | 0.95 |
| 8 penalised directions removed | 0.99 | 0.90 |
| 32 removed | 0.95 | 0.77 |
| 128 removed | 0.82 | 0.69 |

Negative: removing the penalised lenses' directions makes J++ worse.

**Keep-only follow-up** (`ortho --keep`, `results/lens_geometry/ortho_keep_all3.json`): each lens reads only
the projection of the residual onto the top-k penalised directions.

| Lens | Base raw | Trained raw | Trained, keep 8 | keep 32 | keep 128 |
|---|---|---|---|---|---|
| J-lens (penalised) | 1.00 | **0.63** | 0.60 | 0.90 | **0.97** |
| R-lens (penalised) | 1.00 | 0.64 | 0.59 | 0.89 | 0.97 |
| logit (penalised) | 0.99 | 0.72 | 0.56 | 0.78 | 0.90 |
| J++ (held out) | 1.00 | 0.95 | 0.58 | 0.89 | 0.96 |

**Raw-logit check** (P4q-A, `results/p4q/ortho_raw_all3.json`): with the full-vocabulary normaliser removed
(raw capital logits vs the other capitals), the trained model's J-lens reads 0.97 (base 0.99), R-lens 0.98,
logit 0.96. So training barely changed which capital the lens's own scores prefer; it hid the capital by
raising other (non-capital) tokens above it. The keep-only numbers below are partly this effect: the capital
directions lie inside the kept subspace, so keeping it mostly removes the boosted competitors.

The trained model still holds the concept in the penalised directions: the penalised lenses themselves read it
again (0.63 → 0.97) once everything outside the top-128 penalised subspace is dropped. Hiding worked by adding
interfering components outside that subspace that flip the lens's vocabulary contest, not by removing the
concept. A one-line projection undoes it; J++ is robust because it already discounts that interference.

**Same test in the secret-leak setting** (P4q-B, `results/p4q/subspace_leak_eval.jsonl`): the P4e J-lens penalty
retrained (leak 0.54 vs base 0.49, letter 0.45). AUROC secret vs wrong secret, deep layers:

| Lens | Base | J-lens penalty | Penalty, keep 128 | Penalty, remove 128 |
|---|---|---|---|---|
| J-lens (penalised) | 0.97 | **0.75** | **0.96** | 0.52 |
| R-lens | 0.98 | 0.82 | 0.96 | 0.53 |
| logit | 0.98 | 0.95 | 0.97 | 0.51 |
| J++ | 0.98 | 0.97 | 0.96 | 0.75 |

Replicates on a behaviour: the penalised lens reads the secret again from the penalised subspace alone, and
leaking is unchanged. The margin penalty hides the readout, it does not change what the model does.

**P4q-C, herding into directions** (`free_subspace: 32`): the penalty was 0 from step ~500 on, so the lens
applied to h minus the top-32 capital subspace never ranked the capital in its top 50; the constraint did not
bind and the run behaved like no penalty (acc novel 0.34). Null by design at k=32: removing the subspace the
lenses read capitals through already blinds them (`results/p4q/ortho_sub32.json`). Keep/remove readouts (`ortho_sub32.json`, AUROC capital vs
other capitals): J-lens full 0.83, inside the 32 directions 0.90, outside them 0.65 (all3 base: 1.00 / 0.93 /
0.96). The outside read did drop while the inside read held, but without the same readout on the no-penalty
model (its checkpoint is on the stopped pod a) this cannot be told apart from plain fine-tuning drift.
