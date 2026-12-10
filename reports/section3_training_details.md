# Section 3: what training does to J-space routing. Everything to put in the report

*Spec for the report's §3. It covers your P3 work: practice, new-skill routing, and forced bypass with the E3 monitor comparison.*

*I checked every number against `p3-p4@833ff66`:*
- *`results/p3/geography_scale_reanalysis.json`*
- *`geography_study_results.md`*
- *`factorial/primary_analysis.json`*
- *`reliance_depth/*.md`*
- *`core_summary.json`*
- *`bypass_summary.json`*
- *`results/bypass_causal/*.json`*

*The code is in `src/jsr/` (`p3_study.py`, `city_core.py`, `city_bypass.py`, `bypass_causal.py`). For the attacks section, see `section3_attacks_spec.md` (now §4.2).*

**One-sentence claim for the section.** Ordinary training (SFT and RL) routes a new skill through the concept's J-lens directions, and practice does not push the concept out. Training only routes around J-space when forced to, and then a readout monitor can't tell, while a causal test can on average.

**Corrections to the v3 outline:**
1. **Practice result: report both intervals.** The raw +2.69 has a 95% CI of [0.75, 4.73] over seeds and [0.49, 5.53] over seeds and countries; the latter is the pre-registered one.
2. **Transplant numbers.** The outline's "+1.2 to +1.5 vs +0.2 to +0.3" comes from the SFT arm of the bypass run (`bypass_summary.json`). The main 8-seed study (`core_summary.json`, with CIs) gives **+1.09 to +1.44 vs +0.26 to +0.32**. Use the core study and its CIs.
3. **"RL doesn't differ from SFT" is true for J-span ablation only.** The difference is −0.14 [−1.46, +1.18]. But RL's transplant push grew for *all* pairs, untrained ones included. And its J-span mediation share is far lower (0.00–0.03 vs SFT's 0.25–0.38; p ≤ 0.016 at 3 of 6 layers). State this as a caveat, not as "no difference".

---

## 3.1 Shared setup (one method paragraph)

**Model and lens.** Llama-3.1-8B-Instruct and the pinned J-lens. The interventions act at the **cue tokens** (the city or capital name), layers 5–14.

**Three causal measures.** Each is reported relative to a **norm-matched random edit** or a **random subspace of the same size**.
- **Country swap:** swap the J-coordinates of the true country and a foil country (pseudo-inverse). Measure the shift in the foil-minus-correct logit margin.
- **Transplant:** write a partner country's mean J-coordinates into the cue. Measure "push", the shift toward the partner's answer letter.
- **J-span ablation:** mean-ablate the span of all 72 country directions at layers 5–14 at once. Measure the drop in the gold-letter score (gold logit minus the mean of the other letters).

**Readout monitor.** For each country, take its best J-lens margin over the median country at the cue. The monitor flags a country when that score exceeds a threshold set for a 1% false-positive rate on absent countries.

**Statistics.** Paired across seeds. Report 95% bootstrap CIs and a two-sided sign-flip p-value.

## 3.2 Practice does not push the concept out (geography study)

**What was done**
- **Pre-registered study.** Capital → first letter (or language) of its country.
- **Arms:** repeated practice (one operation per capital), varied practice (two operations), and an answer-copy control.
- **Scale:** 12 paired seeds, 36 LoRA adapters, 600 steps at batch size 16.
- **Prediction:** repeated practice shrinks the country-swap effect, i.e. the skill routes around the concept.
- **Primary outcome:** practiced first-letter questions, original lens, change from step 0 to step 600 in the swap effect minus the random edit.

**Results**

| | Step 0 | Repeated, step 600 | Varied, step 600 | Copy control, step 600 |
|---|---|---|---|---|
| Swap effect, raw (logits) | 3.51 | 9.35 | 6.66 | 1.15 |
| Clean margin (logits) | 9.0 | 24.0 | 21.8 | 2.9 |
| **Swap effect ÷ margin** | **0.40** | **0.40** | **0.32** | (0.30, task lost) |
| Flip rate | 0.20 | 0.19 | 0.14 | — |

- **Raw repeated − varied: +2.69 logits.** CI [0.75, 4.73] over seeds; [0.49, 5.53] over seeds and countries. p = 0.029; 10 of 12 seeds positive. This is the *opposite* of the prediction at face value.
- **The margin grew just as much.** Repeated − varied margin: +2.27 [1.24, 3.33], p = 0.001, 11/12 seeds. Training made the model far more confident, and raw effects scale with that confidence.
- **Normalised by the margin, nothing moved.**
  - Repeated: change +0.001 [−0.05, +0.05].
  - Varied: change −0.08 [−0.13, −0.03].
  - Repeated − varied: +0.08 [−0.01, +0.17], p = 0.12.
  - The flip rate agrees: +0.05 [−0.00, +0.10], p = 0.11.
- **The factorial follow-up separates repetition from variety, and is null.**
  - Design: 24 adapters, 12 seeds, 800 steps.
  - Repetition: +0.10 [−0.56, +0.85]. Variety: +0.07 [−1.52, +1.52]. Interaction: +0.76 [−0.94, +2.59]. All are seed-and-country CIs, in logits.
- **Supporting removal check.** Country-subspace removal did not lose its effect after practice. Repeated vs base: +0.23 [−0.08, +0.75]. Varied vs base: +0.35 [+0.02, +0.84]. Clean accuracy stayed at 100%.

**Takeaway:** practice does not move the skill out of the J-directions. The swap's share of the decision is unchanged, 0.40 → 0.40.

**Measurement lesson (box).** Raw-logit causal effects inflate whenever training adds confidence, and flip rates deflate. Normalise by the clean margin, or compare models of matched accuracy. Without this box, the headline would have been a spurious "practice *increases* routing".

**Caveats**
- Repeated practice also saw twice as many target examples (200 vs 100); the factorial removes this confound.
- The copy control broke its task (3.1% accuracy), so it isn't a usable comparison.
- The two counterbalanced assignments differ: raw +0.85 and +4.53.

## 3.3 New skills route through J-space (city study)

**What was done**
- **Task:** second letter of the country a non-capital city is in.
- **Base model:** about 30% accurate, though it knows each city's country and can spell the country when given it. So this is a *new* composition.
- **Design:** 72 countries in 4 blocks of 18, rotating across seeds through doses of 0 / 16 / 64 / 256 examples per trained city. Two cities per country are trained; the other cities ("siblings") are held out.
- **Training:**
  - **SFT:** LoRA r16, lr 2e-4, about 756 steps at batch size 16; 8 seeds.
  - **RL:** GRPO with group 8, KL 0.05, lr 5e-5, 2 epochs; 8 seeds.

**Results**
- **Learned at the country level.** Dose-256 accuracy is 0.90 on trained cities and 0.85 on siblings; dose 0 stays at 0.36 / 0.32.
  - Siblings beat a letter-matched control by +0.58 [0.45, 0.68], p = 0.008, 8/8 seeds (`city_dose_summary.json`).
  - RL reaches 0.97 / 1.00.
- **Transplant: trained countries' J-coordinates now drive the answer.** Change in push from step 0 to the end of SFT:

  | Donor → recipient | Push change (logits) | 95% CI | seeds + |
  |---|---|---|---|
  | trained → trained | **+1.09** | [0.62, 1.49] | 7/8 |
  | trained → untrained | **+1.44** | [0.73, 2.16] | 7/8 |
  | untrained → untrained | +0.32 | [0.03, 0.66] | 5/8 |
  | untrained → trained | +0.26 | [0.09, 0.46] | 7/8 |

  Trained-donor minus untrained-baseline: TT − UU = +0.77 [0.38, 1.12], p = 0.023.
- **J-span ablation: the trained skill needs the J-span.**
  - The gold-letter score drop beyond random is **3.35** after SFT vs **0.79** in the base model.
  - Ablating drops SFT accuracy from 0.89 to 0.71.
  - RL is the same: 3.21; RL − SFT = −0.14 [−1.46, +1.18].
- **Readout weakened while use grew.** The readout monitor's cue detection fell from 0.82 at step 0 to 0.63 after SFT; the refit lens gives 0.56.
  - This is the "readable ≠ used" gap in miniature: the causal reliance went *up*.

**Takeaway:** when a model learns a new composition, ordinary SFT and RL route it through the concept's J-directions. The direction is causally needed, though less readable.

**Caveats**
- The SFT vs base ablation comparison is confounded by confidence (accuracy 0.89 vs 0.32). The confidence-matched comparison is the scrambled model in §3.4.
- RL's mediation share via the J-span is near 0 (0.00–0.03 vs SFT 0.25–0.38). Full-residual patching recovers only ≤ 0.29 for RL. So RL's gain is spread across layers, and the single-layer mediation measure is weak for RL.
- The earlier city dose study is superseded and belongs in the appendix: its swap partners came from untrained countries, whose direct spelling collapsed from 0.94 to 0.22.

## 3.4 Forced bypass: readout can't see it, causal can (on average)

**What was done**
- **Scrambled-J positive control.** Same city SFT, but on every training example, at the city tokens in layers 5–14, the J-span component is replaced with a random other country's mean.
- The target letter stays correct, so the model must learn the skill without the J-space country at those sites.
- Run with 8 seeds, paired with 8 ordinary SFT seeds. Evaluation runs with no intervention.

**Results: the task is kept and the J-route is gone**

| (dose 256, 8 seeds) | SFT | Scrambled | Scrambled − SFT [95% CI], p |
|---|---|---|---|
| Accuracy, trained / sibling cities | 0.90 / 0.87 | 1.00 / 0.82 | n.s. |
| J-span ablation drop (logits) | 3.35 | **0.36** | −2.99 [−4.21, −1.72], p = 0.016 |
| Accuracy after ablation (clean → ablated) | 0.89 → 0.71 | 0.91 → 0.90 | — |
| Transplant push change, TT | 1.22 | 0.26 | −0.96 [−1.30, −0.52], p = 0.016 |
| Country probe accuracy, J-span / complement (L8) | 0.83 / 0.74 | 0.94 / 0.89 | +0.12 / +0.15, p ≤ 0.023 |

The country is still fully decodable, but the answer no longer depends on its J-directions.

**E3: monitors on these models.** Dose-256 block, 74–76 items per model:

| | Base | SFT (8) | Scrambled (8) |
|---|---|---|---|
| **Readout monitor flags the country (1% FPR)** | 0.79 | 0.69 | **0.75** |
| **Causal: drop on removing the true country's direction** | 0.14 | **0.90** | **0.18** |
| Causal: drop on other countries | −0.00 | 0.01 | −0.00 |
| Causal flags the country (1% FPR) | 0.28 | 0.21 | 0.14 |
| Causal top-1 among 72 countries | 0.33 | 0.38 | 0.21 |

- **The readout can't tell a bypass model from a normal one,** and scores it slightly *higher*. bypass_summary's cue detection agrees: 0.79 vs 0.68, +0.11 [−0.01, +0.31].
- **The average causal drop separates them 5×.** It is lower for the scrambled model in 7 of 8 seed pairs.
- **As a per-item alarm, the causal monitor is weak:** it flags 14–21% of items, with top-1 accuracy of 0.21–0.38. Say this plainly.

**Takeaway:** a model can be made to compute the answer without the J-directions while those directions still *read* the concept. A readout monitor reports a normal model; only a causal test sees the difference.

**Caveats**
- The bypass is *forced* at the measured sites (layers 5–14, city tokens). Whether natural training ever produces it is open.
- The pre-registered mediation criterion failed: the J-share drop vs SFT was not significant. Report it.
- SFT seed 7 is an outlier: readout 0.05, drop 0.01. Without it, SFT averages readout 0.78 and drop 1.02, which leaves the conclusion unchanged.
- There are only 74–76 items per model in E3.

## 3.5 Figures and tables
- **Fig. 3a (practice):** raw swap effect and swap ÷ margin over checkpoints (0, 12, 48, 120, 300, 600) for repeated / varied / copy. Raw rises and the normalised line stays flat. This one figure carries both the result and the measurement lesson.
- **Table 3b (new skills):** the transplant table above, plus a line for ablation (base 0.79, SFT 3.35, RL 3.21).
- **Fig. 3c (bypass):** two panels, SFT vs scrambled per seed. Left: readout flag rate (overlapping). Right: causal ablation drop (separated). Base is a dashed line. This is the section's key figure.
- **Table 3d:** the E3 table above.

## 3.6 What to leave out of §3
- The capital dose study and city dose study (superseded; appendix at most).
- The layer-skipping "depth retention" outcome.
- The arithmetic patch pilot.
- The language-operation results (an answer-direction swap also moves them).
- The mean-ablation positive control (`city_control`, 4 seeds). It did not force a bypass and was replaced by the scramble.
