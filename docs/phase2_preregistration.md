# Phase 2: pre-registration (main study, 9 families)

**Status:** FROZEN at the commit "Phase 2: pre-registration (freeze)". This comes after the behaviour screen (§4) and before any Phase 2 intervention data is collected on Llama-3.1-8B-Instruct or Qwen3.5-4B. Later changes are logged under "Deviations".

**Builds on:**
- `PLAN.md` §P2;
- Phase 1b (`results/p1b/README.md`), which passed its pre-registered go-ahead for Phase 2 with the single-layer logit-difference shift as the primary metric;
- the literature review (`reports/J space routing literature review.md`), for the family designs.

**Code that implements this document:**
- `jspace/p2_data.py`: stimuli, the partner rule, and a tokenizer-only stimulus lint (`--check`);
- `jspace/run_p2.py`: the behaviour screen and the interventions;
- `jspace/analyze_p2.py`: the analysis, including the decision rules;
- `jspace/merge_p2.py`: merges the family shards of the main run (§9).

**Disclosure:**
- The code was smoke-tested on Qwen3.5-0.8B on CPU. That model is not part of the study, and its outputs were used only for debugging.
  - The behaviour stage ran on 2 prompts per family × arm, for all 9 families.
  - The main stage ran on 34 prompts (F1–F4), then was stopped once every measure had run.
  - The analyser's decision paths were exercised on noisy synthetic copies of those records.
- The stimulus lint was run on both study tokenizers (no model weights).
- Before the freeze, the behaviour screen (§4) ran a clean forward pass on both study models. It produced correctness and confidence only, with no interventions. Its results were seen before the freeze, and they set `T_ARMS`.
- Phase 1 and 1b results on both models were seen before this design was written.

## 1. Hypothesis

H is unchanged from `docs/phase1_preregistration.md` §1:

> **H.** A concept X enters the J-space, and the output depends causally on X's J-space representation, when X must be handed to a downstream computation that the context specifies. When X is not needed, or is used only through an automatic mapping, the output does not depend on X's J-space representation, even if X can be read out.

**Predicted ordering:** N ≈ A < R ≤ T. Phase 1b supported N ≈ A ≪ R ≲ T in both pilot families on both models.

## 2. Arms

The arms are defined from task structure, as in Phase 1:

| Arm | What the task needs from X |
|---|---|
| **N: not needed** | X's cue is in the prompt, but the output doesn't depend on X. |
| **A: automatic use** | The output depends on X through a habitual mapping that is not instructed (continuing text or code). |
| **R: report** | X is the requested output. |
| **T: transform** | X must be passed to an instructed operation. |

**New in Phase 2: the "label" N arm.** Phase 1b found that F2's N arm (copy "Lima") moves towards the partner's capital by association alone (+3 to +4 logits). In Phase 2, every family except F1 gets a **label N arm**:
- The prompt shows the stimulus, followed by "Label: <word>", and asks the model to copy the label.
- Label words are arbitrary household objects (`LABELS` in `p2_data.py`), assigned to units in order. They are unrelated to X, and they differ between swap partners.
- F1 keeps its Phase 1 N (the passage's first word), whose baseline was already near 0.
- F2's Phase 1 N is kept as a secondary arm, **N_assoc** (an association baseline).

## 3. Families and stimuli

All prompts are raw text with a few-shot prefix in the same format and no chat template.

**Cue tokens:**
- The cue is the span that evokes X: a passage, snippet, sentence, review, place name, expression, line or person.
- The swap is applied at the cue tokens. They are located with the Phase 1 rule (`run_p1.cue_positions`).

**Templates:**
- New families alternate two wordings over items (`meta["template"]`).
- All arms of a unit share the same template.
- F1 and F2 keep their single Phase 1 template.

**Answer tokens:**
- By default, the answer token is the first token of " answer", as in Phase 1.
- When the answer follows text that a space doesn't separate cleanly (code continuations and numbers), the prompt ends where the answer begins. The answer token is then the first token after the prompt in `text + continuation` (`meta["cont"]`).
- Numbers are written after a trailing space in the prompt, because Llama encodes " 7" as " " + "7".

| # | Family | X | Cue | Arms (primary T in bold) | Units | Partners |
|---|---|---|---|---|---|---|
| F1 | Passage language (Phase 1, unchanged) | language (8) | passage | N, A, R, **T** (endonym) | 64 | same sentence, other language |
| F2 | Capital → country (Phase 1, plus label N) | country | capital | N, N_assoc, R, **T_latent**, **T_instr**, T_letter | 55 | other country, other language |
| F3 | Programming language of a snippet | Python, JavaScript, Ruby, PHP, Perl, Rust, Lua, Swift | snippet | N, A (next token: the output statement), R, **T** (creator's first name) | 64 (8 programs × 8 languages) | same program, other language |
| F4 | Tense | past / present / future | sentence | N, A (the second verb, e.g. "…and then she" → washed / washes / will), R, **T** (say red / green / blue) | 75 (25 frames × 3) | same frame, other tense |
| F5 | Sentiment | positive / negative | review | N, A (next word, chosen so that it carries the tone itself, e.g. "loved" / "hated"), R, **T** (say apple / stone) | 80 (40 minimal pairs) | the same pair's other version |
| F6 | Country → capital → first letter / spelled backwards | capital | country name | N, R, **T_letter**, **T_back** | 55 (F2's countries) | other country |
| F7 | Two-step arithmetic (Llama only) | a+b | "a + b" | N, R ("3 + 4 = "), **T** ("(3 + 4) * c = ") | 60 | other item with the same multiplier c |
| F8 | Rhyme (expected null) | the rhyme word | first line of a couplet | N, A (completes line 2), R (a *category* that rhymes), **T** (its first letter) | 50 (46 with a partner) | other item in the same category |
| F9 | Year bridge (negative control, Llama only) | spouse's first name | person's name | N, R (spouse), **T** (spouse's birth year) | 56 | other person |

**Stimulus sources:**
- F1: FLORES-200, unchanged.
- F2, F6: `F2_ITEMS`.
- F3 code, F5 reviews and F8 couplets: hand-written for this study, in `data/p2/`.
- F4 frames and F9 couples: in `p2_data.py`.
- F7 items: drawn with a fixed seed. The constraint c ≠ a + b keeps X out of the T prompt.

**Few-shot prefixes:**
- Two examples, outside the test set.
- F4 uses three examples, one per tense, so that no tense is missing from the prefix.

**Family-specific notes:**
- **F4 and F5 T arms** use an in-context mapping. The instruction names every value of X (all three tenses; positive and negative), so no value is favoured. The lexical-leak check is waived for these arms only.
- **F7 and F9 are Llama only.** Qwen tokenizes numbers digit by digit, so multi-digit answers have no usable first token. On Llama, F9's T answer token is the first three digits of the year (e.g. "196" for 1964), so "correct" there means the correct decade.
- **F1 A (carry-over quirk):** in 3 of the 64 F1 A prompts, the next word starts with a token that is only a space. These are kept unchanged for parity with Phase 1/1b.

**Swap partners** (`p2_data.assign_partners`):
- 2 per unit, chosen cyclically from the same (family, arm, slot), as in Phase 1b.
- A partner must have a different X, a different X token and a different answer token.
- **Design rule:** the partner's answer must be *this* prompt's counterfactual answer, the answer it should give once X is swapped for the partner's X. The slot is chosen to guarantee this:
  - F1, F3, F4 and F5 partners share the sentence, program, frame or pair, so the A continuations match.
  - **F7** partners share the multiplier c, so the partner's T answer is Y × c.
  - **F8** partners share the category, so the partner's rhyme word answers this prompt's category question. The 4 items whose category is unique (ring, king, book, hat) have no partner and do not enter the swap analysis. The two weather items have one partner each.
  - In the other families, the answer depends on X alone (language, country, capital, letter, spouse, birth year, tense colour, sentiment word).
- F2 also requires a different language, as before.
- F5 units have exactly one partner (the other polarity).

**Stimulus lint** (`python -m jspace.p2_data --check <model>`) must pass on both study tokenizers before the freeze. It checks that:
- every prompt is under 512 tokens;
- cue tokenization is consistent;
- answer and X tokens are not whitespace;
- neither the answer nor X appears in the test block of R and T prompts;
- every unit has a partner.

## 4. Behaviour screen and the T-arm inclusion rule (before the freeze)

- **Run:** `run_p2 --stage behaviour --limit 30` on both study models: 30 prompts per family × arm, clean pass only.
- **Inclusion rule:**
  - A candidate T arm (one listed in `T_ARMS` in `analyze_p2.py`) enters its family's primary T only if its accuracy on **Llama** is ≥ 0.80. This is Phase 1's T_letter rule, applied to every candidate T arm.
  - F2's T_letter is not a candidate. It stays a secondary arm, as in Phase 1: it is reported in the tables but never enters F2's primary T.
  - The same arm list is used for Qwen.
  - F8 and F9 are exempt, because they are control families and low accuracy is part of their prediction.
- **Families with no T arm left:** the verdict is "NO T ARM". R−N and the A contrasts are still reported.
- **What gets frozen:** the resulting `T_ARMS` in `analyze_p2.py`.
- **Stimulus fixes:** before the freeze, stimuli may be changed only to fix errors, such as a wrong answer label or a tokenization problem. Each fix is listed here at the freeze.

*Outcome (filled in at the freeze):*
- **Run:** done on RunPod (A40), `--limit 30`, on the draft commit `ed34c44`. The files are in `results/p2/behaviour/`.
- **Llama accuracy of the candidate T arms:**

  | Candidate | Accuracy | Result |
  |---|---|---|
  | F1 T | 1.00 | kept |
  | F2 T_latent | 1.00 | kept |
  | F2 T_instr | 0.97 | kept |
  | F3 T | 0.70 | **excluded** |
  | F4 T | 0.93 | kept |
  | F5 T | 1.00 | kept |
  | F6 T_letter | 0.97 | kept |
  | F6 T_back | 0.03 | **excluded** |
  | F7 T | 0.97 | kept |
  | F8 T | 0.17 | kept (exempt) |
  | F9 T | 0.50 | kept (exempt) |

- **Frozen `T_ARMS`:** F3 has no T arm, so its verdict will be "NO T ARM". F6's T is T_letter alone. Every other family keeps its candidates.
- **F3 T misses are knowledge failures, not label errors.** All 9 misses are on Rust (Graydon), Lua (Roberto) and Swift (Chris), whose labels are correct. So no stimulus is changed.
- **Qwen gets the same list, as pre-registered,** although its own accuracy is low on F1 T (0.33) and F6 T_letter (0.43). Phase 1 showed the same Qwen F1 T headroom confound. Qwen's T contrasts in these two families are therefore read with that caveat.
- **A arms have low accuracy on Llama:** F1 A 0.47, F4 A 0.43, F5 A 0.07. These arms predict an open-ended next word, so the labelled word is often not the top-1. The misses are plausible alternatives (for example "watched" for "washed", "very" for "delighted"), not label errors. A arms have no inclusion rule, and the A contrasts are analysed as planned.
- **Stimulus fixes:** none.

## 5. Measures

**Layer bands:** unchanged from Phase 0 (`run_p1.BANDS`).

| | Swap | Ablation |
|---|---|---|
| Llama-3.1-8B-Instruct | L5–14 | L11–20 |
| Qwen3.5-4B | L6–14 | L11–20 |

**Primary measure:** the Phase 1b measure, unchanged.
- **Method:** the J-lens X-swap at the cue tokens, at each single layer of the swap band, with each of the 2 partners.
- **Metric:** the shift of the logit difference towards the partner's answer:

  shift = [logit(a_Y) − logit(a_X)]_swapped − [logit(a_Y) − logit(a_X)]_clean, exactly as in `docs/phase1b_preregistration.md` §3.

- **Summary per prompt:** the mean over band layers, then the mean over partners. The layer-max is secondary.

**Controls and robustness, at the same positions and layers:**
1. **Random swap:** two Gaussian directions with the norms of the J-lens vectors.
2. **Answer-swap:** swap the J-lens vectors of a_X and a_Y. R and T arms only, and only when the answer token is not X's own token.
3. **J++ and R-lens X-swaps:** the same metric, used for lens agreement (PLAN.md §P2).
4. **Band X-swap:** all band layers at once (the Phase 1 measure), for comparison.

**Secondary measure: ablation** (PLAN.md §P1/P2).
- **Method:** remove the top-10 J-space directions at every position except the first, over the ablation band, sparing the clean model's own top-10 predictions.
- **Control:** `random_tokens_matched`, with **8 draws** per prompt (Phase 1 used 3; PLAN.md suggests 20–100). This was 20 at the freeze; see Deviations. It removes exactly the same squared norm per position and layer.
- **Effect:** the drop in the clean answer's log-prob, and the drop in its margin, each net of the mean control.

**Exploratory:** the final-token counterfactual patch, with and without a J-clamp (as in Phase 1 §4.3), scored by shift.

**Descriptive: readout.**
- For each of J, J++, R-lens and the logit lens, per layer, at the cue and at the final token.
- False positives come from the other X values of the same family, plus a neutral-prompt base rate.

## 6. Analysis

**Units and statistics:** as in Phase 1b.
- **Unit:** (family, item, X).
- **Contrasts:** paired across arms within a unit.
- **Intervals:** 95% bootstrap CIs over units (10,000 resamples), with two-sided bootstrap p.
- **T:** the mean of the family's included T arms (§4).
- **N:** the label N, except in F1.

**Primary tests:** T − N on the primary metric, in each **test family** F1–F7 present for the model, using all units. Holm correction is applied over these tests.

**Per-family verdict on Llama** (the Phase 1b rule):
- **SUPPORTED** if the T − N CI is above 0, the R − N CI is above 0, and the T − N Holm p < 0.05.
- **CONTRADICTED** if the upper bound of the T − N CI is below half the R − N mean.
- Otherwise **INCONCLUSIVE**.
- **MEASURE INVALID** if the validity gate fails: in the R arm, J-lens minus random must have a CI above 0.
- **NO T ARM** if no T arm passed §4.

F8 and F9 get the same statistics and are reported with their predictions (§7). They are not part of the Holm set or the overall decision.

**Pooled test (PLAN.md's family-level analysis):**
- A **two-level bootstrap** (resample families, then units within each family; 10,000 resamples) of the mean of family means.
- Computed for T − N, R − N, T − R, A − N and A − R, over test families that are neither MEASURE INVALID nor NO T ARM.

**Overall decision on Llama:**
- **SUPPORTED** if the pooled T − N and R − N CIs are both above 0, **and** at least half of the test families present (4 of 7) are SUPPORTED.
- **CONTRADICTED** if the upper bound of the pooled T − N CI is below half the pooled R − N mean.
- Otherwise **INCONCLUSIVE**.

**Secondary and sensitivity analyses:**
- **Mixed model:** `shift ~ arm + (1 + arm | family) + (1 | template)` on unit × arm values (N, R, T) in the test families. This is PLAN.md's model. The paired bootstrap stays primary, as decided in Phase 1.
- **Correct-only subset:** units correct in N, R and every included T arm.
- **Whole-word subset:** units whose X swap token decodes to X's whole first word (e.g. " Lima", but not " Br" for Brasília). Some X and answer tokens are generic fragments. Contrasts are paired within units, so these fragments add noise rather than bias; this subset checks whether they dilute any family's result.
- **F2 association check (§7):** the paired contrast N_assoc − N.
- **Lens agreement:** T − N and R − N with J++ and R-lens vectors. A family's effect is called lens-robust if all three CIs are above 0.
- **Layer onset** (descriptive): the first layer where X reaches rank ≤ 10 in at least 50% of a cell's prompts at the final token. An onset is claimed only when J, J++ and R-lens all have one and they lie within 2 layers of each other (PLAN.md §P2).
- **Key secondary checks:**
  - In T arms, X-swap minus answer-swap > 0.
  - A − N ≈ 0 and A − R < 0 in the A families.
  - The random-swap version of each contrast ≈ 0.
  - Ablation net effect ordering N ≈ A < R, T.
- **Forest table** (plus a plot, if matplotlib is available): every family, with its prediction, contrasts and verdict, including failures.

**Replication:** Qwen3.5-4B gets the identical analysis on F1–F6 and F8. It is reported but does not count towards the decision.

## 7. Per-family predictions

| Family | Prediction |
|---|---|
| F1–F7 (test) | N ≈ A < R ≤ T: T − N > 0, R − N > 0, A − N ≈ 0, A − R < 0. |
| F2 | Additionally, N_assoc > N: the Phase 1 copy arm carries an association baseline that the label N does not. |
| F5 | H's prediction stands. The paper found that sentiment classification survives ablation, so R − N may be the weakest of the test families. |
| F8 rhyme | **Expected null.** No reliable R − N or T − N, and A ≈ N. Rhyme planning was ≤ 5% recall under every lens in prior work. |
| F9 year bridge | **Negative control.** R − N > 0, because the spouse is reported. T − R < 0, because the bridge is expected to be decodable but not used for the year. Low T accuracy is expected. |

## 8. What Phase 2 decides

| Outcome on Llama | Next step |
|---|---|
| Overall SUPPORTED | PLAN.md §P3 (practice → automaticity), on the SUPPORTED test family with the largest T − N. |
| Overall INCONCLUSIVE | Report the family-level pattern (forest table). P3 proceeds only on a family that is individually SUPPORTED. |
| Overall CONTRADICTED | Report it. P3 is not run. |

## 9. Budget

The figures below count arms where a step applies; otherwise there's nothing to run.
- **Llama:** 2,230 prompts. **Qwen:** 1,882 prompts.
- **Per prompt:** about 120 forward passes:
  - 2 partners × 10 layers × (3 lenses + random + answer);
  - the band swap;
  - the clamp;
  - the ablation and its 8 control draws.
- **Sharding:** the main run is split by family across three pods per model, using `run_p2 --families`:

  | Shard | Llama | Qwen |
  |---|---|---|
  | A | F1, F2, F9 (754 prompts) | F1, F2 (586) |
  | B | F3, F4, F7 (736) | F3, F4 (556) |
  | C | F5, F6, F8 (740) | F5, F6, F8 (740) |

  Partners, readout vocabularies and neutral base rates are all within-family, so sharding does not change any record. The exception is the random draws (the random swap control and the ablation control), which come from a different random sequence. `jspace/merge_p2.py` concatenates the shards into `<model>.jsonl` and `<model>_neutral.json`. It checks that every family is present exactly once with its full prompt count, and that the shards agree on layers, lenses and draws.
- **GPU:** H100 80GB preferred, then A100 80GB, L40S, RTX 6000 Ada, A40 or A6000. The GPU type may differ between shards.
- **Time:** not yet measured at full size. Roughly 2–6 hours per shard.
- **Behaviour screen:** a few minutes per model.
- **Total:** about $50–100 on Secure Cloud, within PLAN.md's $63–125 for P2.

## Deviations

- **2026-11-30, ablation control draws cut from 20 to 8 (§5, §9).**
  - **Why:** runtime. The main run was taking too long for the project's schedule, and the swap shift, the primary measure, doesn't depend on ablation.
  - **When:** after the freeze, before any main-run output was analysed.
  - **Effect:** ablation is a secondary measure. Each prompt's control mean is now an average of 8 draws instead of 20, so per-prompt ablation effects are noisier (about 1.6× the control's standard error). This is still more than Phase 1's 3, but below the 20–100 that PLAN.md suggests.
  - **Unchanged:** no other measure, analysis or decision rule changes.
  - **Shards:** every shard must use the same count, and `merge_p2.py` refuses to merge shards whose counts differ. Any shard started with 20 draws is rerun with 8.
