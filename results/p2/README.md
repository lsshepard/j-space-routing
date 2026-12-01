# Phase 2: results (main study, 9 families)

**Pre-registration:** `docs/phase2_preregistration.md`, frozen at commit `fbd2288`. One deviation (ablation control draws 20 → 8) is logged there, in commit `31f42b4`; the main run used that commit.

**Full analyser output** (`jspace/analyze_p2.py`, unchanged since the freeze):
- Llama: `llama3.1-8b-it_report.md`, forest plot `llama3.1-8b-it_report_forest.png`
- Qwen: `qwen3.5-4b_report.md`, forest plot `qwen3.5-4b_report_forest.png`

**Raw records:** `<model>.jsonl` and `<model>_neutral.json`, merged with `jspace/merge_p2.py` from the 3 family shards per model. Each shard's pod log is in `shards/`.

**Behaviour screen:** `behaviour/`. It set the frozen `T_ARMS` (see pre-registration §4).

**Primary metric:** as in Phase 1b, the shift of the logit difference towards the partner prompt's answer caused by the J-lens X-swap at the cue tokens. Swaps are at single layers; the shift is averaged over the swap band and over the available partners (up to 2 per prompt; 1 in F5, where X is binary, and 0–2 in F8, leaving n = 46 units with ≥ 1 partner).

**Intervals:** 95% paired bootstrap CIs over units. Pooled results use a two-level bootstrap (families, then units).

**Run:** 6 main-run pods (1× A100-SXM4-80GB each), all on `31f42b4`, with no failures or retries. Each shard took 4.2–6.3 h, which is 24–35 s per prompt.

## 1. Pre-registered decision

**Llama-3.1-8B-Instruct** (primary model): **overall SUPPORTED**, the minimum that qualifies.
- **Pooled T − N:** +2.06 [+0.26, +4.12].
- **Pooled R − N:** +2.16 [+0.59, +3.85].
- **Test families SUPPORTED:** 4 of 7, against a bar of 4.

| Family | T − N | R − N | Validity gate (R: J − random) | Verdict |
|---|---|---|---|---|
| F1 passage language | +3.59 [+2.88, +4.33] | +3.33 [+2.68, +4.03] | +3.94 | **SUPPORTED** |
| F2 capital → country | +5.59 [+4.53, +6.68] | +4.96 [+3.99, +5.98] | +4.97 | **SUPPORTED** |
| F3 code language | — | +0.22 [+0.14, +0.30] | +0.23 | NO T ARM |
| F4 tense | +0.02 [−0.00, +0.04] | +0.13 [+0.10, +0.16] | +0.12 | **CONTRADICTED** |
| F5 sentiment | +0.13 [+0.09, +0.16] | +0.26 [+0.23, +0.30] | +0.27 | **SUPPORTED** (not lens-robust) |
| F6 country → capital | +0.98 [+0.59, +1.41] | +2.11 [+1.36, +3.00] | +2.12 | **SUPPORTED** |
| F7 arithmetic | +0.05 [+0.01, +0.09] | −0.01 [−0.03, +0.00] | −0.01 | MEASURE INVALID |
| F8 rhyme (expected null) | +0.03 [−0.00, +0.06] | +0.08 [+0.02, +0.14] | +0.07 | (control; rule: INCONCLUSIVE) |
| F9 year bridge (negative control) | +0.12 [+0.03, +0.22] | +0.19 [+0.10, +0.29] | +0.21 | (control; rule: SUPPORTED) |

**Qwen3.5-4B** (replication): **overall SUPPORTED**, with the same family pattern.
- **SUPPORTED:** F1 (+4.52), F2 (+9.97), F5 (+0.03 [+0.01, +0.05]) and F6 (+1.07).
- **CONTRADICTED:** F4 (T − N −0.01 [−0.03, +0.02]).
- **NO T ARM:** F3.
- **Pooled T − N:** +3.12 [+0.23, +6.81].
- **Bar:** 3 of 6 test families.

**Disclosure: Qwen F5 meets both the SUPPORTED and the CONTRADICTED criterion.**
- **SUPPORTED:** the T − N and R − N CIs are above 0, and Holm p = 0.002.
- **CONTRADICTED:** the T − N upper bound (0.05) is below half of R − N (0.18 / 2 = 0.09).
- **What decides it:** the pre-registration (§6) doesn't say which rule takes precedence. The analyser checks SUPPORTED first.
- **Effect on the all-units decision:** none. Scored as CONTRADICTED, Qwen has 3 of 6 SUPPORTED, which is still at the bar.
- **Qwen F8** (the expected-null control) meets both criteria in the same way.
- **On Llama,** no family meets both.

**Outcome under §8:** proceed to Phase 3 on the SUPPORTED test family with the largest T − N. That is **F2** on both models.

**Sensitivity:** the reports print contrast CIs and validity gates for the correct-only and whole-word subsets (verdicts and pooled CIs are printed only for all units). Applying the analyser's SUPPORTED-first rule to those subsets gives the same test-family verdicts and overall SUPPORTED on both models (control F8 fails the validity gate in correct-only on both models, at n = 10 and n = 4 paired units, and Llama F9 reaches three-lens T − N agreement in both subsets). In Qwen's whole-word subset (n = 36), however, **F6** (T − N +1.43 [+1.00, +1.95], R − N +4.13 [+3.35, +5.02]; 1.95 < 4.13 / 2 = 2.06) also meets both SUPPORTED and CONTRADICTED, so under CONTRADICTED-first Qwen whole-word would drop to 2 of 6 SUPPORTED (INCONCLUSIVE).

## 2. What the decision rests on

The overall SUPPORTED needs to be read with four facts in view.

1. **Half of the support is the two pilot families.**
   - F1 and F2 reuse the Phase 1 stimuli in R and T and the Phase 1b metric. All shared arms repeat Phase 1b almost exactly (for example Llama F1 T − N +3.59 against +3.57, and F2 T − N_assoc +2.44 against +2.45; Qwen F2 T − N_assoc +5.67 against +5.66). Phase 2 replaced F2's primary N with a new household-label baseline near zero (+0.01 Llama, +0.08 Qwen), raising headline F2 T − N from +2.45 to +5.59 on Llama and +5.66 to +9.97 on Qwen.
   - They are a successful replication, not new evidence.
   - Among the **five new test families**:
     - **F6** is strongly supported, and lens-robust on both models.
     - **F5** is supported only statistically (see point 3).
     - **F4** contradicts H on both models.
     - **F3** lost its T arm at the behaviour screen.
     - **F7** fails the validity gate.

2. **The swap measure is only sensitive in three families.**
   - **F1, F2 and F6:** even the R arm, where X must be reported, moves by 2–5 logits on Llama (gate +2.1 to +5.0).
   - **F3, F4, F5, F8 and F9:** on Llama, the R arm moves by only 0.08–0.28 logits (gates +0.07 to +0.27; R − N +0.08 to +0.26). The gates pass because the CIs are narrow, not because the effect is large.
   - In those families, "T − N is small" mostly says that swapping the J-lens direction of the word X ("past", "positive", "Python") at the cue tokens barely moves *any* arm. The model does not seem to carry those concepts as the J-lens direction of that word at those positions.
   - Qwen is the same in F4 and F5 (gates +0.12 and +0.18). It is somewhat more sensitive in F8 (R − N +0.32, gate +0.33), and clearly more in F3 (R − N +1.92).

3. **F5's SUPPORTED is no stronger than the control families.** At this sensitivity, the controls give T − N effects as large as F5's:

   | | F5 sentiment (test) | Control families |
   |---|---|---|
   | Llama | +0.13 | F9 negative control: +0.12 [+0.03, +0.22] |
   | Qwen | +0.03 | F8 expected null: +0.06 [+0.01, +0.13] |

   F5 is also not lens-robust on either model (R-lens T − N +0.02 [−0.00, +0.05] on Llama and +0.01 [−0.01, +0.03] on Qwen), and it meets the CONTRADICTED criterion on Qwen (§1). So F5 should not count as evidence for H, although the pre-registered rule counts it. Without F5, Llama would have 3 of 7, which is below the bar. **The overall SUPPORTED on Llama depends on a family whose effect can't be told apart from the controls.**

4. **F7 tests nothing.**
   - X is the sum (5–18, a single token on Llama; two-digit in 40 of 60 items), which never appears in the test block (7, 9 and 18 appear in the fixed few-shot prefix). The cue is the operands "a + b".
   - Swapping the J-lens direction of the sum token at the operands has no effect, even in R (gate −0.01 [−0.01, +0.00]).
   - A computed number is not stored as its number token's J-lens direction at the operand tokens, so this swap cannot test H for arithmetic as designed.

**Pre-registered secondary: the mixed model.** It does not by itself support T > N.
- **Llama:** R +1.79 [+0.42, +3.16]; T +1.72 [−0.09, +3.53] across the 6 test families with a T arm (including F7; excluding F7 gives T +2.06 [−1.98, +6.10] and `converged: False`). The report says `converged: True`. During the run, statsmodels also printed ConvergenceWarnings to the console (the MLE may be on the boundary of the parameter space; the Hessian is not positive definite). Those warnings are not saved in the report files.
- **Qwen:** the model did not converge (`converged: False`).

The paired bootstrap stays primary, as decided in Phase 1.

## 3. Secondary checks

| Check | Llama | Qwen |
|---|---|---|
| Random-swap version of every contrast ≈ 0 | ✔ All point estimates within ±0.03 (95% CI bounds within ±0.04). | ✔ All point estimates within ±0.02 (95% CI bounds within ±0.04). |
| X-swap minus answer-swap > 0 in T arms | ✔ F1 +4.24, F2 +1.51, F5 +0.15, F6 +1.09, F9 +0.15. ✘ F4, F7, F8: not different from 0. | ✔ F1 +4.09, F2 +2.85, F5 +0.02, F6 +1.11. ✘ F4, F8: not different from 0. |
| R ≤ T (T − R ≥ 0) | **Not supported.** Pooled −0.10 [−0.68, +0.39]. T < R in F4 (−0.11), F5 (−0.13) and F6 (−1.13). T > R in F2 (+0.63), and in F7 (+0.06 [+0.02, +0.10]), where the measure is invalid. | **Not supported; leans negative.** Pooled −0.56 [−1.28, +0.04]. T < R in F1 (−0.94 [−1.28, −0.60]), F4 (−0.11), F5 (−0.15) and F6 (−1.82) (plus control F8, −0.26). F2: +0.21 [−0.44, +0.85]. Qwen's F1 T accuracy is 0.28, the headroom confound noted in the pre-registration §4. |
| A − N ≈ 0 | **Mixed.** Pooled (F1, F4, F5; F3 has no T arm) +0.12 [−0.11, +0.38] ✔. F1 −0.11 [−0.30, +0.09] ✔. Above 0 in F3 (+0.20), F4 (+0.08) and F5 (+0.39) (and control F8, +0.06). | **✘ Above 0 in every A family:** F1 +1.27, F3 +0.78, F4 +0.26, F5 +0.21 (and control F8, +0.14). Pooled (F1, F4, F5) +0.58 [+0.20, +1.24]. |
| A − R < 0 | ✔ F1 (−3.44) and F4 (−0.05 [−0.08, −0.03]), both across all three lenses. ≈ 0 in F3 (−0.03 [−0.09, +0.04]) and control F8 (−0.02 [−0.07, +0.03]). ✘ F5: +0.13 [+0.07, +0.19] on J-lens (not lens-robust; §5.4). Pooled (F1, F4, F5) −1.12 [−3.37, +0.12], CI includes 0. | ✔ F1 (−4.19) and F3 (−1.15 [−1.54, −0.77]) (and control F8, −0.18), all across all three lenses. ≈ 0 in F5 (+0.03 [−0.01, +0.07]; R-lens +0.03 [+0.00, +0.06]). ✘ F4: A − R +0.15 [+0.10, +0.21], with all three lenses agreeing: A exceeds R. Pooled (F1, F4, F5) −1.34 [−4.13, +0.15]. |
| F2: N_assoc > N | ✔ +3.15 [+2.58, +3.77] | ✔ +4.30 [+3.63, +4.99] |
| F8 rhyme: expected null | Mostly null. T − N +0.03 [−0.00, +0.06]. R − N +0.08 and A − N +0.06 are small but above 0. | **Not null.** The rule verdict is SUPPORTED. T − N +0.06 [+0.01, +0.13], R − N +0.32, A − N +0.14, all above 0. |
| F9 negative control: R − N > 0 and T − R < 0 | ✔ R − N +0.19. ✘ T − R −0.07 [−0.18, +0.04] is not below 0. T − N +0.12. | (Llama only) |
| Lens agreement on T − N (three CIs above 0) | F1, F2, F6. Not F5. | F1, F2, F6. Not F5. |
| Ablation ordering N ≈ A < R, T | Not observed (§4). | Not observed (§4). |

## 4. Ablation and readout (secondary and descriptive)

**Ablation:** top-10 J-space directions, minus norm-matched random-token directions, with 8 draws across the 10-layer ablation band (L11–20). **It shows no consistent arm ordering or cross-model pattern.**
- **The predicted ordering N ≈ A < R, T does not appear on either model.**
- **Confidence does not explain it.** Arms with nearly the same median clean log-prob (≈ −0.02) give very different net drops:
  - On Llama, F6 T_letter drops +2.04 and F2 T_letter +1.34, while F6 R drops +0.02.
  - R arms are near 0 on Llama in F1 (+0.01), F2 (+0.04), F3 (+0.05), F4 (+0.08), F6 (+0.02) and F7 (+0.00), but well above 0 in F5 (+0.55), F8 (+0.83) and F9 (+2.39). On Qwen, F2 R drops +1.17 while F4 R is −0.16.
- **The two models disagree,** sometimes in sign. F6 T_letter is +2.04 on Llama and −0.29 on Qwen. On Qwen, 16 of 30 cells have negative net differences: in most of those the random control lowers the answer more than J-space ablation does, while in F4 R, F4 T and F5 T both increase clean log-prob (and J-space increases it more).
- **Two design confounds identified post-hoc:**
  - **Multi-layer norm mismatch (`jspace/core.py`):** `random_tokens_matched` matches `topk`'s squared projection norm online at each layer. Over L11–20, `topk` depletes the top-10 J-space directions at L11 (cell-mean `frac_removed` 0.8–1.1%), whereas `random_tokens_matched` removes orthogonal random directions at L11 and re-targets the intact J-space energy at L12–20 (cell-mean `frac_removed` 1.5–2.3%)—removing 1.76×–2.17× as much cumulative energy as `topk` in every cell (mean 2.02× on Llama, 1.92× on Qwen). That accounts for the negative net differences.
  - **Position-local sparing (`jspace/core.py`):** the ablation spares each position's own clean top-10 next-token predictions. In R arms where the answer *is* X (all R arms), the answer is spared at the final token (94–100% of prompts even in Llama F5, F8 and F9 R), yet F5, F8 and F9 R still drop because upstream representations at cue and intermediate positions are not spared for the final answer (and in F9 R, X's final-token onset is L21–24, after L11–20).
- **Conclusion:** this ablation isn't usable as a test of H in this design. It is reported in full in the reports, and any later use needs a new, pre-registered design.

**Readout:**
- **In F1, F2, F3 and F6, the cue hit rate barely depends on the arm.** With the three lens readers (J, J++ and R-lens; the logit lens is much lower in all four of these families), X reaches rank ≤ 10 at similar rates across arms within each reader:
  - F1 and F2: 89–100% of units;
  - F6: 51–67%;
  - F3: 31–73% on Llama and 59–89% on Qwen, depending on the reader (on Qwen, 59–62% under J-lens and R-lens, 80–89% under J++).
- **So in these families, readout can't separate the arms,** while the swap can where it is sensitive. That was the Phase 1 motivation.
- **Elsewhere, J-lens hit rates are low:**
  - On Llama, F5 R reaches 0.34 (against 0.06–0.12 for the other arms), F4 T reaches 0.16 (against 0.00–0.04), and F7 drops from N (0.18) and R (0.10) to T (0.02), while F8 (0.10–0.12) and F9 (0.07–0.11) stay flat across arms.
  - On Qwen, J-lens hit rates are 0.00–0.01 in every arm of F4 and F5 (in F4 the logit lens is higher, at 0.08–0.20), and 0.08–0.10 across arms in F8.
- **Final-token onsets:** where all three lenses have one, they agree within 2 layers in most cells. The exceptions are F2 T_latent and F7 T on Llama, F3 T and F4 R on Qwen, and F5 R on both.

## 5. Interpretation

1. **Where the swap measure works, H's main contrast holds on both models, and it replicates in a new family.**
   - In F1, F2 and F6, J-space swaps in report and transform arms move the output by about 1–10 logits.
   - The label N arms move by −0.01 to +0.08 (Llama F2 and F6: +0.01 and +0.02; Qwen: +0.08 and −0.01).
   - F1's N arm, a Phase 1 design that keeps the passage, moves by +0.61 on Llama and +0.63 on Qwen. That is still far below R and T.
   - Random swaps move by about 0.
   - F6 (country → capital, with a first-letter transform) is new, and it is lens-robust on both models.
2. **Transform does not beat report.**
   - On Llama, T − R is centred on 0. On Qwen it leans negative: pooled −0.56, partly because of the F1 headroom confound.
   - T is below R in F4, F5 and F6 on both models, and in F1 on Qwen. The F6 T arm (first letter of the capital) shifts *less* than R, though still well above N.
   - The data support **N < R ≳ T**. They do not support R ≤ T as a rule.
3. **H's scope is untested for attribute concepts, computed values and multi-hop person bridges.**
   - Tense, sentiment, code language, sums, rhyme targets and bridge spouse names all give R-arm swap effects of ≤ 0.3 logits on Llama. The word-token J-lens swap does not reach how the model represents these concepts.
   - So small T − N in these families says little about routing either way. That includes F4's CONTRADICTED and F5's SUPPORTED.
4. **"Automatic" is not the same as "not needed".**
   - Llama's A ≈ N holds only in F1 (−0.11) and in the F1/F4/F5 pool (+0.12 [−0.11, +0.38]). A − N is above 0 in F3, F4 and F5 (and control F8).
   - Qwen's A − N is above 0 in every A family, and in F4 A exceeds R under all three lenses.
   - The Llama F5 result where A exceeds R (+0.13) holds only for the J-lens. Under J++ and R-lens, A − R is −0.12 and −0.01, so it is not lens-robust.
   - The automatic arm is the weakest part of the predicted ordering, especially on Qwen.

## 6. Implications for Phase 3

- **Family:** per §8, F2 (capital → country), the SUPPORTED family with the largest T − N on both models. F6 is the backup: also lens-robust, and its transform task is new.
- **Measure:** keep the single-layer logit-difference swap. Don't use this ablation to track the practice → automaticity shift. It gave no interpretable pattern here, so any ablation in Phase 3 needs a new design, pre-registered.
- **Scope claim:**
  - Any Phase 3 conclusion is about entity-like concepts (languages, countries, capitals). Phase 2 gives no evidence about attribute concepts, computed values or multi-hop person bridges.
  - On Llama, Phase 2's overall SUPPORTED rests on F1, F2 and F6, plus F5, which can't be told apart from the controls.
- **Pre-registration fix:** state which verdict wins when both the SUPPORTED and CONTRADICTED criteria hold.
- **Compute:** 31.2 A100-80GB hours of run time across the 6 shards (plus ~10 min setup across pods). That averages 27.4 s per prompt across the 4,112 prompts for a grid of 94 forward passes on average (up to 120 on Llama and 110 on Qwen).
