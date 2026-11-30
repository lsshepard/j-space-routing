# Phase 1b: pre-registration (a more sensitive swap measure)

**Status:** FROZEN at the commit that adds this file, before any Phase 1b data is collected on Llama-3.1-8B-Instruct or Qwen3.5-4B. Later changes are logged under "Deviations".

**Why Phase 1b exists:** Phase 1 (`results/p1/README.md`) found the predicted N ≈ A < R < T ordering on Qwen3.5-4B. On Llama-3.1-8B-Instruct, the primary model, the pre-registered metric (drop in the clean answer's log-prob) was close to blind. Llama is near-certain of most answers (median log-prob about −0.02). The J-lens swap shifted its logits by 1.5–2.3 towards the partner's answer, yet almost never changed the top answer.

**Phase 1b changes only the measure.** The stimuli, swap partners, J-lens, swap positions and swap band are identical to Phase 1.

**Code:**
- `jspace/run_p1b.py`: interventions.
- `jspace/analyze_p1b.py`: analysis and decision rules.

**Disclosure:** both scripts were smoke-tested on Qwen3.5-0.8B on CPU (2 prompts per family × arm). That model is not part of the study. Phase 1 results on both study models were seen before this design was written.

## 1. Hypothesis and arms

The hypothesis (H) and the arms (N, A, R, T) are unchanged from `docs/phase1_preregistration.md` §1–3. The predicted ordering is still **N ≈ A < R ≤ T**.

T_letter is still analysed only if its accuracy is ≥ 0.80.

## 2. Interventions (all at the cue tokens; J-lens vectors)

For each prompt and each of its 2 swap partners (the same partner rule as Phase 1):

1. **J-lens X-swap at single layers:** one forward pass per layer of the pre-registered swap band. The bands are:
   - Llama: L5–14 (10 layers);
   - Qwen: L6–14 (9 layers).
2. **Random swap at single layers:** two Gaussian directions with the same norms as v_X and v_Y, redrawn for every swap.
3. **Answer-swap at single layers:** swap the J-lens vectors of the two answers. Only in T arms, and only where the answer is not X.
4. **Band X-swap:** the Phase 1 measure, all band layers at once. Kept for comparison.

Final-token swaps are dropped, because they had no effect in Phase 1 on either model. Ablation and the clamp are not repeated.

## 3. Measures

### Primary metric

The **logit-difference shift towards the partner's answer**:

  shift = [logit(a_Y) − logit(a_X)]_swapped − [logit(a_Y) − logit(a_X)]_clean

- a_X is the clean prompt's answer token; a_Y is the partner prompt's answer token.
- It is defined in **every** arm. In N and A, a_Y is what the partner prompt would produce (its first word, next word, or capital).
- It is a raw logit difference, so it does not saturate when the model is confident.

### Summary per prompt

- **Primary:** the mean over the single layers of the band, then the mean over partners.
- **Secondary:** the max over layers, then the mean over partners.
- **Also reported:**
  - the flip rate (top-1 becomes a_Y);
  - the log-prob drop;
  - the band-swap shift;
  - clean confidence by arm (log-prob and margin).

## 4. Analysis

- **Unit and statistics:** as in Phase 1. Unit = (family, item, X). Paired contrasts across arms within a unit, 95% bootstrap CIs over units (10,000 resamples), and a two-sided bootstrap p.
- **Primary tests:** T − N for F1 and for F2, on the primary metric, all units. **Holm** correction over these 2 tests. (Phase 1 had 4, because it also had a final-token position.)
- **Decision rules on Llama, per family** (same as Phase 1, applied to the new metric):
  - **SUPPORTED** if the T − N CI is above 0, the R − N CI is above 0, and the T − N Holm p < 0.05.
  - **CONTRADICTED** if the upper bound of the T − N CI is below half the R − N mean.
  - Otherwise **INCONCLUSIVE**.
- **Validity gate:** the measure counts as valid on a model only if J-lens minus random is above 0 (CI) in the R arm of both families. If it fails on Llama, the Llama verdict is reported as "measure invalid", not as a test of H.
- **Key secondary checks:**
  - F1: A − R < 0 and A − N ≈ 0.
  - T arm: X-swap minus answer-swap > 0.
  - T − R ≥ 0.
  - The random-swap version of each contrast ≈ 0.
- **Sensitivity analysis:** units correct in all scored arms, with the same scored arms as Phase 1.
- **Replication:** Qwen3.5-4B gets the identical analysis. It is reported but does not count towards the decision.
- **How to read the N arm:** in F2, N copies the capital ("Word: Lima ->" → "Lima"). A swap there can push the output towards the partner's capital through association alone, without routing. N is therefore the *association baseline*. H predicts that T and R exceed it, not that it is zero.

## 5. What Phase 1b decides

| Outcome | Next step |
|---|---|
| Llama SUPPORTED in at least one family, and the validity gate passes | Proceed to Phase 2 with this metric as primary. |
| Llama CONTRADICTED while Qwen supports H | Report the model disagreement. Phase 2 runs both models, and the result is framed as model-dependent. |
| Llama INCONCLUSIVE, or the gate fails | Redesign the stimuli to lower the ceiling (zero/one-shot prompts) before Phase 2. |

**Deferred to Phase 2 design:** a redesigned F2 "not needed" arm for ablation. Phase 1b has no ablation.

## 6. Budget

Roughly 42–62 forward passes per prompt × 531 prompts per model. Expect about 2–3 hours on one A40 per model, run on separate pods in parallel: about $3 in total.

## Deviations

_None yet._
