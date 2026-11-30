# Phase 1 pilot: pre-registration

**Status:** FROZEN at git tag `prereg-p1`. The tag is created before any Phase 1 data is collected on Llama-3.1-8B-Instruct or Qwen3.5-4B. Every later change is logged under "Deviations".

**Builds on:** Phase 0 (`results/p0/README.md`) and the literature review (`reports/J space routing literature review.md`).

**Code that implements this document:**
- `jspace/p1_data.py`: stimuli
- `jspace/run_p1.py`: interventions
- `jspace/analyze_p1.py`: analysis, including the decision rules

**Disclosure:** before freezing, the code was smoke-tested on Qwen3.5-0.8B on CPU, using 2 prompts per family × arm. That model is not part of the study, and those outputs were used only for debugging.

## 1. Hypothesis

Taken from the J-lens paper's own Limitations section:

> **H.** A concept X enters the J-space, and the output depends causally on X's J-space representation, when X must be handed to a downstream computation that the context specifies. When X is not needed, or is used only through an automatic mapping, the output does not depend on X's J-space representation, even if X can be read out.

Phase 0 showed that **readout presence is not routing**: at layer 0, Qwen's logit lens already reads "Peru" at the token "Lima". H is therefore tested with **causal** measures. Readout is descriptive only.

## 2. Arms

Arms are defined from task structure before any data is collected, never from whether the J-space is used.

| Arm | What the task needs from X | Predicted causal dependence on X's J-space direction |
|---|---|---|
| **N: not needed** | The cue for X is in the prompt; the output doesn't depend on X. | none |
| **A: automatic use** | The output depends on X through a habitual mapping that is not instructed. | low |
| **R: report** | X is the requested output. | high |
| **T: transform** | X must be passed to an instructed operation (explicit or latent). | highest |

**Predicted ordering:** N ≈ A < R ≤ T.

## 3. Families and stimuli

All prompts are raw text with a two-example few-shot prefix in the same format. No chat template is used.

### F1: Language of a passage (X = language name)

- **Passages:** single FLORES-200 dev sentences, parallel across languages. There are 8 sentence indices × 8 languages (Spanish, French, German, Italian, Portuguese, Dutch, Polish, Swedish), giving 64 units.
- **Few-shot examples:** one English and one Finnish sentence, from sentence indices outside the test set.
- **Prompts per arm:**
  - **N:** "Passage: … / The first word of the passage above is" → the passage's first word.
  - **A:** "Passage: …". The passage is truncated after 60% of its words. The target is the true next word.
  - **R:** "… / The language of the passage above is" → the language name.
  - **T:** "… / The name of this language, written in that language itself, is" → the endonym (Español, Français, Deutsch, Italiano, Português, Nederlands, Polski, Svenska).
- **Cue tokens:** the passage tokens.

### F2: Capital → country (X = country)

- **Items:** 55 countries (`F2_ITEMS`). France and Japan are used only as few-shot examples.
- **Prompts per arm:**
  - **N:** "Word: Lima ->" → Lima.
  - **R:** "Lima is the capital of" → Peru.
  - **T_latent:** "The official language of the country whose capital is Lima is" → Spanish.
  - **T_instr:** "Take the country whose capital is Lima. Its official language is" → Spanish.
  - **T_letter** (secondary): "The first letter of the name of the country whose capital is Lima is" → P. It is analysed only if its accuracy is ≥ 0.80.
- **No A arm:** F2 has no clean automatic arm, and we don't invent one.
- **The primary T** for F2 is the mean of T_latent and T_instr.
- **Cue tokens:** the capital's tokens.

### Swap partners

Each unit gets 2 partners, chosen cyclically from the same arm:
- **F1:** the same sentence index, in a different language.
- **F2:** a different country, with a different language, a different answer token and a different X token.

### Neutral prompts

20 neutral English sentences are used to measure the per-token false-positive base rate of the readout.

## 4. Measures

**Pre-registered layer bands from Phase 0** (inclusive):

| | Swap | Ablation |
|---|---|---|
| Llama-3.1-8B-Instruct | L5–14 | L11–20 |
| Qwen3.5-4B | L6–14 | L11–20 |

Every intervention is applied at **all layers of its band at once**.

### 4.1 Primary measure: the X-swap with J-lens vectors

- **Method:** at the given positions, exchange the coordinates of the residual within span{v_X, v_Y}, where v is the J-lens vector of the first token of " X" and " Y".
- **Position sets:** (a) all cue tokens, which is **primary**; (b) the final token, which is secondary.
- **Effect:** the drop in log-probability of the clean correct answer, averaged over the 2 partners. The same metric applies to every arm, so the arms are comparable.
- **Also recorded:**
  - for R and T arms, the shift in logit difference towards the partner's answer, and the flip rate;
  - top-1 change.
- **Controls, at the same positions and layers:**
  1. **Answer-swap:** swap the J-lens vectors of the two answers. This applies to T arms only; in R arms the answer is X.
  2. **Logit-lens vectors:** v = gamma ⊙ W_U[t].
  3. **Random directions:** two Gaussian directions with the norms of v_X and v_Y, with a new draw for each swap.
- **Lens robustness:** the same swap with J++ and R-lens vectors.

### 4.2 Secondary measure: ablation

- **Method:** remove the top-10 J-directions at every position except the first, over the ablation band. The clean model's own top-10 next-token predictions are spared.
- **Control:** `random_tokens_matched`, with 3 random seeds per prompt. It projects out random-token J-vectors and removes **exactly the same squared norm** per position and layer.
- **Effect:** the J-space drop minus the mean control drop.

### 4.3 Exploratory measure: final-token counterfactual patch with a J-clamp

This implements the plan's "J-coordinate clamp".
- **Patch:** at the final token, over the swap band, replace the residual with the partner prompt's residual.
- **Clamped version:** the same, except that the component in the span of the J-lens vectors is kept at its clean value. The span covers the top-10 lens tokens of both runs plus X and Y.
- **Mediated fraction:** 1 − clamped drop / unclamped drop.

### 4.4 Descriptive measure: readout

- **Score:** the best rank of X over its tokenization variants, per layer, under J-lens, J++, R-lens and the logit lens. It is taken at the cue tokens (best over cue positions) and at the final token.
- **False positives:** the rank ≤ 10 rate for the other concepts of the same family, on the same prompt.
- **Base rate:** the neutral-prompt rate, which absorbs token-frequency bias.
- **Expectation:** X may be readable in every arm, including N.

## 5. Analysis

- **Unit:** (family, item, X). Contrasts are paired within a unit, across arms.
- **Primary analysis:** all units, using log-prob metrics. **Secondary analysis:** only units correct in every scored arm:
  - F1: N, R, T;
  - F2: N, R, T_latent, T_instr.

  The A arm is not filtered on correctness.
- **Statistics:**
  - **Primary:** the mean paired contrast with a 95% bootstrap CI over units (10,000 resamples).
  - **p-values:** two-sided bootstrap p.
  - **Holm correction** across the four T−N tests: 2 families × 2 position sets.

  This **replaces the mixed-effects model** in the earlier draft. Paired unit-level bootstrap is simpler and makes fewer assumptions. Mixed models may be reported as a sensitivity analysis only.
- **Decision rules,** for the J-lens X-swap at the **cue** position on **Llama**, per family:
  - **SUPPORTED** if the T−N CI is above 0, the R−N CI is above 0, and the T−N Holm p < 0.05.
  - **CONTRADICTED** if the upper bound of the T−N CI is below half the R−N mean.
  - Otherwise **INCONCLUSIVE**.
  - **F1 only:** we additionally report A−R. The prediction is A < R, with the CI below 0.
- **Key secondary checks:**
  - In T arms, at the cue position: the X-swap effect minus the answer-swap effect. H predicts this is > 0.
  - The ablation difference ordering, N ≈ A < R, T.
- **Replication:** Qwen3.5-4B gets the identical analysis, reported but not counted towards the decision.

## 6. Go / no-go for Phase 2

- **Go** if at least one family is SUPPORTED or CONTRADICTED, and the answer-swap control behaves interpretably.
- **Redesign the measure** before adding families if:
  - X-swap effects are indistinguishable from answer-swap effects everywhere; or
  - no arm shows any X-swap effect above the random control.

## 7. Budget

Roughly 25–35 forward passes per prompt × 531 prompts per model. That is about 30–60 A6000-minutes for both models, around $1.

## Deviations

- **2026-11-30 (administrative, no change to design or analysis):** the git proxy for this environment rejects tag pushes, so the `prereg-p1` tag exists only locally. The authoritative freeze point is commit `a25f018` on branch `claude/sharp-carson-6cnvvs`. It was pushed at about 05:35 UTC, before the Phase 1 pod started its runs.
- **2026-11-30 (engineering, no change to design or analysis):** `run_p1.py` now appends each prompt's record to the output file as soon as its interventions finish, instead of writing everything at the end. The per-model timeout became configurable. Both changes protect against losing a run to a timeout. Qwen3.5-4B runs on a second pod in parallel. The Llama run on the first pod uses the frozen code unchanged.
- **2026-11-30 (data loss, no change to design or analysis):** the first Qwen3.5-4B pod finished, then stopped itself before its results were downloaded. A bug in the download poller meant the "done" line was missed, and the pod had no persistent volume, so the results were erased. Qwen3.5-4B was re-run with identical code (commit `26dc3be`) on a fresh pod. No results from the lost run were seen, except progress-log lines.
- **2026-11-30 (post-hoc diagnostics, clearly labelled as such):** `results/p1/README.md` §2 adds analyses that were not pre-registered: clean-confidence by arm, and a CPU check on Qwen3.5-0.8B comparing a band-wide swap with single-layer swaps. They inform the Phase 1b redesign. They do not change the pre-registered verdicts.
