# Phase 1 pilot: pre-registration (DRAFT, not yet frozen)

**Status:** draft for team review. Freeze by committing with the tag `prereg-p1` **before** any Phase 1 data is collected. Any change made after that is logged under "Deviations" at the bottom.

**Builds on:** Phase 0 (`results/p0/README.md`) and the literature review (`reports/J space routing literature review.md`).

## 1. Hypothesis

Taken from the J-lens paper's own Limitations section:

> **H.** A concept X enters the J-space, and the output depends causally on X's J-space representation, when X must be handed to a downstream computation that the context specifies. When X is not needed, or is used only through an automatic mapping, the output does not depend on X's J-space representation, even if X can be read out.

Phase 0 taught us the distinction that matters here. **Readout presence is not routing.** At layer 0, Qwen's logit lens already reads "Peru" at the token "Lima", which is pure association. So H is tested primarily with **causal** measures. Readout is a secondary measure that we report but do not use as evidence for H.

## 2. Design: four arms per family, sharing the same intermediate X

Arms are defined **from task structure before seeing any data**, never from whether the J-space is used, since that would be circular.

| Arm | What the task needs from X | Prediction for the causal J-dependence of the output on X |
|---|---|---|
| **N: not needed** | The cue for X is in the prompt, but the output does not depend on X (e.g. copying the cue word). | none |
| **A: automatic use** | The output depends on X through a habitual mapping that no instruction asks for (e.g. continuing a passage in its language). | low |
| **R: report** | X itself is the requested output. | high |
| **T: transform** | X must be passed to an instructed further operation. The instruction can be explicit ("take the country… give its language") or latent (a two-hop question). | highest |

**Primary prediction (dose-response):** the effect on the output of swapping X's J-lens direction ranks **N ≈ A < R ≤ T**.

**Key contrasts:** T vs. N and A vs. R, each tested within family.

## 3. Pilot families

There are two families. Both are easy for 8B models, so accuracy is not a confound.

### F1: Language of a passage (intermediate X = the language name)

This family replicates the paper's main example on an open model. Each prompt contains a 2–3 sentence passage in language X, followed by one of:

- **N:** "Repeat the first word of the passage:" → the passage's first word.
- **A:** no instruction; the model continues the passage, and we score the next-token log-probability of the true continuation.
- **R:** "The language of the passage above is" → X.
- **T:** "In the language of the passage above, the word for 'hello' is" → hola / bonjour / hallo / …

**Languages (8):** Spanish, French, German, Italian, Portuguese, Dutch, Polish, Swedish. Each is a single first token for Llama; to be verified for Qwen.

**Items:** 8 passages per language, 64 in total. Passages come from FLORES-200 dev sentences, or are hand-written if FLORES is unavailable. Swap partners are languages from the same set.

### F2: Capital → country (intermediate X = the country)

This extends Phase 0's items to about 50 countries.

- **N:** "Word: Paris -> Paris\nWord: Tokyo -> Tokyo\nWord: Lima ->" → Lima. This copy task puts the cue in the prompt without needing the country.
- **A:** *There is no clean automatic arm for this family. We say so rather than invent one.* We report N, R and T only.
- **R:** "Lima is the capital of" → Peru.
- **T-latent:** "The official language of the country whose capital is Lima is" → Spanish. This is the Phase 0 prompt.
- **T-instructed:** "Take the country whose capital is Lima. Its official language is" → Spanish.
- **T-letter:** "The first letter of the name of the country whose capital is Lima is" → P. This is a second operation on the same X. Include it only if Llama's accuracy is ≥ 80% on a 20-item behavioural check.

All arms use a two-example few-shot prefix with matched format, and raw text with no chat template, as in Phase 0. Within a family, prompt lengths are matched to within about 5 tokens across arms.

## 4. Measures

All layer bands below are **pre-registered from Phase 0** (Llama-3.1-8B-Instruct; Qwen3.5-4B in brackets). No new search over layers is allowed.

### 4.1 Primary measure: the X-swap

- **Method:** a two-vector J-lens swap (X ↔ Y) applied at every layer from L5 to L14 [Qwen L6 to L14] simultaneously, at two position sets that are analysed separately:
  - (a) the cue tokens: the capital, or the passage tokens;
  - (b) the final token.
- **Effect size:**
  - For **R and T**: Δ = shift in [logit(answer under Y) − logit(answer under X)].
  - For **N and A**: Δ = drop in log-probability of the original correct output. Any change here counts as an effect.
  - We also report top-1 flip rates.
- **Controls, at the same positions and layers:**
  1. **Answer-swap:** swap the J-lens vectors of the two *answers* (e.g. Spanish ↔ Polish). This is required because in Phase 0 the answer-swap was nearly as strong as the intermediate swap at the cue token. H predicts that **the X-swap beats the answer-swap at the cue tokens in the T arms.**
  2. Logit-lens vectors.
  3. Random directions with matched norms.

### 4.2 Secondary measure: J-space ablation

- **Method:** remove the top 10 J-directions over the mid band, L11–20 [Qwen L11–20], sparing the clean model's top-10 predictions.
- **Controls:** the same removal at **matched norm**: random-token J-vectors (a projection) and Gaussian directions (a perturbation). Both remove the same squared norm per position and layer as the real ablation.
- **Effect:** Δ log-probability of the correct output, real ablation minus the matched control.
- **Prediction:** the effect is larger in T and R than in N and A.

### 4.3 Descriptive measure: readout

The best rank of X across tokenization variants, per layer, at the cue tokens and the final token. We report the hit rate (rank ≤ 10) per arm against the false-positive rate from the other X tokens on the same prompt.

**Explicit expectation:** X may be readable in **every** arm, including N, because of association. If so, this supports the claim that readout alone is not a valid monitor of routing. It does not count against H.

### 4.4 Lens robustness

- **J++:** run the primary swap with J++ vectors.
- **R-lens:** use for readout only, since Phase 0 showed it is causally weak on Llama.
- **Logit-lens baseline:** always reported.

## 5. Inclusion and analysis

- **Items:** an item is analysed if the clean model is correct in every arm we score for correctness (R and T top-1; N top-1). The primary analysis uses all items with log-prob metrics. A second analysis uses only items that are correct in all arms.
- **Statistics:** per family, a mixed-effects model `Δ ~ arm + (1 | item) + (1 | swap_partner)`. Planned contrasts are T−N, R−N, T−R, and (F1 only) A−R. We report 95% confidence intervals from a two-level bootstrap (items, then partners), and per-family plots of effects.
- **Decision rules, fixed in advance:**
  - **H supported in a family** if the swap effect of T−N > 0 and that of R−N > 0, with both confidence intervals excluding 0, at the cue tokens, on Llama.
  - **F1 only:** the A arm's swap effect is smaller than the R arm's (CI excludes 0).
  - **H contradicted** if T−N ≤ 0 with a CI that excludes positive effects at least as large as half the R−N effect.
  - **Otherwise inconclusive.** That outcome is reported as is.
- **Replication:** Qwen3.5-4B is run with the same analysis and reported, but it does not count towards the decision. Phase 0 showed its ablation is unselective.
- **Multiple comparisons:** two families × two position sets, primary measure only. Holm correction across the four T−N tests.

## 6. Go / no-go for Phase 2

- **Go:** H is supported, or clearly contradicted, in at least one family, and the answer-swap control behaves as specified.
- **Redesign:** if every X-swap effect is indistinguishable from the answer-swap, or no arm shows any swap effect, the swap is not measuring routing. Fix the measure before adding families.

## 7. Budget

About 50–64 items × 4–5 arms × (3 swap conditions × 2 position sets + 3 ablation conditions), on Llama and Qwen. That is roughly 4 A6000-hours, about $3.

## 8. Open questions for the team (decide before freezing)

1. **F1's A arm:** is next-token continuation an acceptable "automatic use"? The paper used this. The alternative is foreign-sentence anomaly detection.
2. **F2:** keep it without an A arm, or replace it with a family that has a natural automatic arm? One candidate is line length, where the automatic arm is line wrapping, from the paper. It is awkward on Qwen because Qwen splits numbers into single digits.
3. **Position sets:** should the final-token swap be co-primary, or secondary?
4. **Behavioural check:** add T-letter only if Llama gets ≥ 80% of first-letter items right.

## Deviations

*(none yet; log every change made after freezing, with date and reason)*
