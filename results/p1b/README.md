# Phase 1b: results (more sensitive swap measure)

**Pre-registration:** `docs/phase1b_preregistration.md`, frozen at commit `78e6655`.

**Full analyser output:**
- Llama: `llama3.1-8b-it_report.md`
- Qwen: `qwen3.5-4b_report.md`

**Raw records:** `<model>.jsonl`.

**Primary metric:** the shift of the logit difference towards the partner prompt's answer, caused by the J-lens X-swap at the cue tokens. Swaps are at single layers; the shift is averaged over the swap band and over the 2 partners.

**Intervals:** 95% paired bootstrap CIs over units.

## 1. Pre-registered verdicts

**Llama-3.1-8B-Instruct** (primary model): **SUPPORTED in both families.**

| Family | T − N | R − N | Holm p | Verdict |
|---|---|---|---|---|
| F1: language of a passage | +3.57 [+2.87, +4.31] | +3.34 [+2.69, +4.04] | < 0.0001 | **SUPPORTED** |
| F2: capital → country | +2.45 [+1.84, +3.09] | +1.82 [+1.26, +2.42] | < 0.0001 | **SUPPORTED** |

**Validity gate: passed.** In the R arms, J-lens minus random is +3.94 (F1) and +4.97 (F2), with CIs far above 0. Every random-swap version of a contrast is within ±0.01 of 0.

**Qwen3.5-4B** (replication): **SUPPORTED in both families.**
- F1: T − N +4.57 [+3.89, +5.28].
- F2: T − N +5.66 [+4.66, +6.74].

**Outcome under §5 of the pre-registration:** proceed to Phase 2, with this metric as primary.

## 2. Shift by arm (layer-mean J-lens X-swap, logits)

| Model | Family | N | A | R | T | Answer-swap (T) |
|---|---|---|---|---|---|---|
| Llama | F1 | +0.59 | +0.50 | +3.94 | **+4.17** | +0.50 |
| Llama | F2 | +3.15 | — | +4.97 | **+5.61** | +4.08 |
| Qwen | F1 | +0.62 | +1.91 | **+6.05** | +5.19 | +1.06 |
| Qwen | F2 | +4.40 | — | +9.85 | **+10.06** | +7.23 |

## 3. Secondary checks

| Check | Llama | Qwen |
|---|---|---|
| F1 A − R < 0 | −3.43 [−4.12, −2.77] ✔ | −4.14 [−4.69, −3.60] ✔ |
| F1 A − N ≈ 0 | −0.09 [−0.28, +0.10] ✔ | +1.29 [+0.74, +1.88] ✘. Correct-only subset (n = 17): +0.58 [−0.15, +1.45] |
| T − R ≥ 0, F1 | +0.23 [−0.04, +0.50] (≈) | −0.86 [−1.20, −0.52] ✘. Qwen fails the F1 T task (accuracy 0.27). |
| T − R ≥ 0, F2 | **+0.63 [+0.22, +1.05]** ✔ | +0.20 [−0.45, +0.85] (≈) |
| X-swap minus answer-swap (T), F1 | +4.22 [+3.41, +5.09] ✔ | +4.13 [+3.51, +4.78] ✔ |
| X-swap minus answer-swap (T), F2 | +1.51 [+0.58, +2.43] ✔ | +2.85 [+1.32, +4.45] ✔ |

The conclusions hold in the subset of units correct in every scored arm (see the reports).

## 4. Interpretation

1. **The main step is between "not needed or automatic" and "report or transform".** That holds in both models and both families.
   - **Same concept, same token, different role.** "Spanish" sits at the same passage tokens in every F1 arm. Its J-space direction moves the output about 7× more when the task reports or uses the language than when it doesn't.
   - **Automatic use behaves like "not needed".** Continuing the passage depends on the language, but the A arm looks like N: exactly so on Llama, and on Qwen once restricted to correct units.
   - **This is the core claim of H.** Readout cannot see this distinction. In Phase 1, X was readable at the cue in every arm.
2. **Transform beats report only weakly.**
   - On Llama, T ≥ R in both families; the difference is significant in F2.
   - On Qwen, T ≈ R in F2, and T < R in F1, where Qwen mostly fails the transform task.
   - So the data support **N ≈ A ≪ R ≲ T**, not a clear R < T.
3. **The answer-swap control is beaten everywhere.** Swapping the concept moves the output more than swapping the answer itself. The cue tokens therefore carry the intermediate concept, not just a precomputed answer.
4. **F2's N arm has a large association baseline** (Llama +3.15, Qwen +4.40). When the task is only to copy "Lima", swapping Peru → Brazil still pushes the output towards "Brasília". This is exactly why N was defined as an association baseline: R and T exceed it by about 2–5.5 logits. F1's N arm is close to 0, because a passage's first word is not associated with the language name.
5. **Why Phase 1 under-measured Llama:**
   - The ceiling: flip rates are still only 0.08–0.17 even with shifts of 4–6 logits.
   - On Llama, the band swap is **about half as strong** as the mean single-layer swap (F1 R: +2.09 vs +3.94).
   - On Qwen the two are similar, which matches the CPU check on Qwen3.5-0.8B.
6. **Layer profile:**
   - On Llama, the effect peaks around L9–13 and collapses at L14.
   - On Qwen, it rises through L6–9 and then plateaus.

## 5. Implications for Phase 2

- **Primary metric:** the single-layer logit-difference shift, with layer-mean as the summary. Keep the random swap and the answer-swap as controls, and keep the validity gate.
- **Keep N as an explicit association baseline,** and pre-register the contrasts against it. Where possible, design N arms whose answers are not associated with X (like F1), so that baseline is near 0.
- **The T > R question needs transform tasks the models actually solve,** and at least one where the answer is far from X in association. F1-T (endonym) is too hard for Qwen.
- **Cost:** about 20–25 min per model per 531 prompts on an A40 (≈ $0.25). Phase 2 at 8–10 families is cheap.
