# Final report outline: J-space routing

*Prepared from a full review of `main` (P0, P1, P1b, P2, the literature review) and the unmerged `p3-p4` branch (P3 studies, P4 follow-ups, lie-to-the-lens, binding). Every number below comes from a results file in one of those two branches. File pointers are given so the writer can check them.*

---

## 0. The story in one paragraph

**Being readable in the J-space is not the same as being used through it.** In two open models, the same concept at the same tokens drives the output through its J-lens direction when the task asks the model to *name or transform* it. It barely does so when the model uses the concept *automatically* (continuing a passage) or only *by association*. Yet the J-lens reads the concept at those tokens equally well in every case. We show this with pre-registered causal swaps on Llama-3.1-8B-Instruct and Qwen3.5-4B. We then ask what training does. When a model learns a new concept-dependent skill, the skill runs through the concept's J-space direction, and more practice does not push it out. But a model can be *made* to learn the same skill around the J-space, and the J-lens monitor still reads the concept at the same rate even though it is no longer used. Throughout, readout alone cannot tell "present" from "used", and the causal swap can. One caveat bounds every claim: the swap only reaches entity-like concepts (languages, countries, capitals). For attributes and computed values it is silent, so we cannot test routing there.

Working title: **"Readable is not used: causal tests of when concepts are routed through the J-space"**

Why this story fits Jack Lindsey: the paper proposes the routing criterion and says it is untested. We are the first pre-registered, multi-family, open-model test of it. We add two things he will care about for monitoring: (a) where the instrument stops working, and (b) evidence that a readout monitor misses an off-workspace route that training can install.

---

## 1. The claims, ranked by strength

| # | Claim | Strength | Evidence |
|---|---|---|---|
| C1 | Instructed use routes through the J-space and automatic use mostly does not, for the same concept at the same tokens | **Strong.** Pre-registered, 2 models, lens-robust, controls at ~0 | F1 A vs R/T; F2 N_assoc vs T; answer-swap control |
| C2 | Readout at the cue cannot tell these cases apart | **Strong** (descriptive, but large and consistent) | Cue hit rates of 89–100% in every arm of F1/F2 |
| C3 | The word-token swap is silent outside entity concepts, so H is untestable there with this tool | **Strong** as a negative result about the instrument | R-arm gates ≤0.3 logits in F3, F4, F5, F7, F8, F9; arithmetic patch: sum is 0% in the numeral J-span |
| C4 | Newly learned skills route through the J-space, and practice does not push them out | **Moderate–strong.** 8 seeds, SFT and RL | City transplant swaps; P3 Study 1 reanalysed; factorial null |
| C5 | Training can install a route around the J-space that the J-lens monitor does not notice | **Moderate.** 8 seeds; positive control; site is fixed by construction | Scrambled-J-space training: dependence collapses, readout stays |
| C6 | Transform engages the J-space more than report (graded engagement) | **Not supported.** Report as a failed prediction | T−R pooled −0.10 (Llama), −0.56 (Qwen) |
| C7 | Training against the lens makes all Jacobian lenses read a decoy, while a linear probe partly survives | **Preliminary.** 1 seed | `results/lie/v1` |

The report is built on C1–C5 and is honest about C6. C7 goes in only if it is replicated (see §5).

---

## 2. Proposed structure

### 1. Introduction (≈1 page)
- J-lens monitoring is being adopted for auditing. A monitor that reads concepts the model is not using, or misses ones it is using, gives false reassurance.
- Gurnee et al. (2026) state the routing hypothesis H in their limitations: concepts enter the J-space when handed to a context-specified computation and are bypassed when the computation is automatic. Their evidence is about 20 passages on Claude, with no pre-registration.
- Our contributions, one line each, mapped to C1–C5. Lead with "readable ≠ used".

### 2. Background and setup (≈1 page)
- J-lens, J++ and R-lens in two sentences each. Lens vectors are rows of `W_U · diag(γ) · J_l`.
- **The instrument:** the two-vector pseudoinverse swap at the cue tokens, at single layers. **The metric:** logit-difference shift toward the partner's counterfactual answer. **The controls:** a norm-matched random swap, an answer-direction swap, and the same swap with J++ and R-lens vectors.
- Models: Llama-3.1-8B-Instruct (primary) and Qwen3.5-4B (replication), with Neuronpedia lenses. **State plainly** that the lenses target the final block, not the penultimate layer the paper uses.
- Lens validation from P0, compact: the J-lens reads the latent country from L4–6 at the capital token while the logit lens needs L19–24. Swaps work in L5–14, and logit-lens and random swaps give 0.00. → one small table, or fold into the appendix.

### 3. Design: same concept, different jobs (≈1 page)
- The four arms, defined from task structure *before* data: N (not needed), A (automatic), R (report), T (transform). Give one worked example per arm for F1 (language of a passage) and F2 (capital → country).
- Pre-registration as a process: frozen commits per phase, logged deviations.
- **Important framing decision:** the meaningful contrasts are **A vs R/T** (F1) and **N_assoc vs R/T** (F2). In those, the output depends on X in both arms and only the *role* of X differs. The "label N" arm added in P2 is a *floor*: the partner's answer is an unrelated label, so no hypothesis predicts a shift there. Use it as a sanity check, not as the headline baseline. (Using it inflated F2's headline T−N from +2.45 to +5.59 on Llama, and a careful reader will notice.)

### 4. Result 1: routing depends on the task, and readout cannot see it (the core, ≈2 pages)
- **Figure 1 (the money figure):** for F1 on both models, swap shift by arm (A, R, T), placed next to the cue readout hit rate by arm. The swap bars differ a lot; the readout bars are all near 1.0. A version is already sketched in `scripts/p2_figures.py` → `p2_readout_vs_swap.png`.
- Numbers (P2, all units, layer-mean J-lens shift in logits):
  - **F1, Llama:** A +0.50, R +3.94, T +4.19. A−R −3.44 [−4.13, −2.78]. Cue readout ≥0.94 in every arm.
  - **F1, Qwen:** A +1.90, R +6.09, T +5.15. A−R −4.19 [−4.74, −3.65].
  - **F2, Llama:** N_assoc +3.16 vs T +5.60. **F2, Qwen:** +4.38 vs +10.05. Copying "Lima" already moves toward the partner's capital, so the entity-identity part of the swap is real, but the task adds 2.4–5.7 logits on top.
- **Controls, in one table:** random swap within ±0.03 everywhere. X-swap beats answer-swap in T arms (Llama F1 +4.24, F2 +1.51, F6 +1.09). The effect is lens-robust (J, J++ and R-lens CIs all above 0 in F1, F2 and F6).
- **Why the answer-swap matters:** in R the answer token *is* X, so "the swap just promotes token X" is a live worry. T arms, where the answer is not X (endonym, language, first letter), carry the argument. Lead with T.
- **Second-family replication:** F6 (country → capital → first letter) is new in P2 and lens-robust on both models (T +0.99 Llama, +1.05 Qwen; answer-swap ~0.03–0.07). It has no A arm, so it shows *use*, not the *contrast*.
- **Supporting, label as exploratory:** the final-token counterfactual patch. In F1-A the whole-residual patch moves the output a lot (+4.9 Llama, +4.7 Qwen), but only 8% / 18% of that goes through the J-span. In F1-R on Llama it is 73%. The language information *is* used for continuation; it just isn't carried by the J-space. This is the "present but bypassed" signature. Caveat: on Qwen, R/T patches are ~0 because X reaches the final token only at L18–24, after the patched band.
- **Descriptive layer profile (optional panel):** on Llama F1, the cue-swap effect is flat over L7–13 and collapses at L14, exactly the layer where X first appears at the final token (onset L14 under all three lenses). The swap window closes when the concept has been handed off.

### 5. Result 2: where the instrument stops working (≈1 page)
- In tense, sentiment, code language, sums, rhyme and spouse bridges, even the **report** arm moves ≤0.3 logits on Llama (validity gates +0.07 to +0.27; F7 −0.01). "Small T−N" there says nothing about routing. Say so, including about our own pre-registered verdicts (F4 CONTRADICTED and F5 SUPPORTED are both uninformative).
- **Independent confirmation from P3** (arithmetic activation patching, `p3-p4:results/p3/arithmetic.md`): a donor patch at the operands moves the answer by +17.9 logits; projected onto the two numeral J-directions it moves it by **+0.00**, while the complement gives +17.95. The sum is not stored as its numeral's J-direction.
- A hypothesis worth one paragraph, not a claim: attribute labels ("past", "positive") appear at the *final* position late (F4 R onset L15–17), so they are assembled at read-out rather than carried at the cue. A cue-position swap cannot reach them. That points to what a better instrument would need.
- **Honest consequence for the pre-registered headline:** Llama's overall "SUPPORTED" needed 4 of 7 families and got exactly 4, one of which (F5) cannot be told apart from the control families. State the clean summary instead: *supported in all three families where the instrument is sensitive (F1, F2, F6), untestable in the rest.* This reads as more trustworthy, not less.

### 6. Result 3: what training does to the route (≈2 pages)
- **6a. Practice does not push the concept out.** Capitals (P3 Study 1, 36 adapters, 12 seeds). The pre-registered raw-logit contrast says repeated practice *increased* J-reliance (+2.69 [+0.49, +5.53]). The confidence gap grew by almost exactly as much (+2.27), and the normalised effect (effect ÷ gap) did not move (0.40 → 0.40; contrast +0.08, p = 0.12). The factorial follow-up (24 adapters) found no repetition or variety effect (+0.10 and +0.07 logits, CIs straddling 0). Conclusion: no evidence that practice removes the route. **Methods lesson worth a box:** raw-logit causal effects inflate whenever training adds confidence, so normalise by the clean margin.
- **6b. New learning runs through the J-space** (city → country → second letter, 8 seeds; `core_summary.json`, `bypass_summary.json`). This is a task the base model cannot do (≈30%), so training has to build something. After SFT, held-out sibling cities of trained countries reach 87%, against 26% for cities of untrained countries, so learning is at the country level. Transplanting a *trained* country's J-coordinates moves the answer to that country's newly learned letter (TT push +1.2, TU +1.5, vs +0.2–0.3 for untrained pairs). Multi-layer ablation of the country span at the cue costs 3.35 logits after training vs 0.79 at base. RL (GRPO) does not differ from SFT (ablation difference −0.14, CI [−1.46, +1.18]).
- **6c. But the route is a default, not a necessity, and the readout misses it.** Positive control: scramble the country's J-span at the city tokens during training. The model learns the task as well (trained 100%, siblings 82%). The causal dependence collapses: ablation 3.35 → 0.36 (p = 0.016, 7/8 seeds), TT transplant −0.96. The country stays linearly decodable outside the J-span (probes 0.87–0.89). And the **J-lens monitor at 1% FPR still flags the country at the cue in 79% of prompts (SFT model 68%).** This is the training-time version of Result 1: readable, not used. Caveat to state: the bypass is forced at the very sites we measure, so this shows the detector can tell the difference, and that models *can* route around. It does not show they do so naturally.
- Figure 2: a 3-model panel (base, SFT, scrambled) × {accuracy, ablation dependence, transplant push, J-lens monitor recall}.

### 7. Discussion (≈1 page)
- **For monitor users:** J-lens readout at the cue is a "retrieved" signal, not a "used" signal. Pair it with a causal check, and know the check only covers entity concepts.
- **Relation to Gurnee et al.:** our results agree with their language-ID result (continuation largely unmoved) and the present-but-not-causal bypass mode. We do not replicate graded engagement (T > R).
- **"Automatic" is not binary:** Qwen's A arm still moves +1.3 above N. So say "much less", not "none".
- **Limitations, upfront:** two small models; single cue-position instrument; lenses fit to the final block; the F1 A-arm counterfactual (the partner's next word at a different point in a different-language sentence) is imperfect, which the patch analysis only partly addresses; ablation was unusable (below).

### 8. Appendix
- A1. P0 lens validation tables.
- A2. P1 → P1b: why log-prob drop at ceiling hid the effect (0.05 nats became 3.6 logits on the same data). A useful negative lesson.
- A3. The full P2 forest table for all 9 families, including failures, plus the SUPPORTED/CONTRADICTED tie disclosure for Qwen F5 and F8.
- A4. Why the band ablation was dropped: online norm matching across layers made the control remove about 2× more energy than the treatment.
- A5. Pre-registration documents and deviation log.
- A6. (If replicated) lie-to-the-lens, see §5.

---

## 3. What I would cut, and why

| Cut | Why |
|---|---|
| Band ablation (P0 E, P1 §3, P2 §4) | A design confound makes it uninterpretable (the control removes 1.8–2.2× more energy) and the two models disagree in sign. One appendix paragraph as a lesson. |
| T > R "graded engagement" as a finding | It failed. Mention it once as a failed prediction. |
| F3, F4, F5, F7, F8, F9 as routing evidence | The instrument is insensitive there. They belong in the *scope* section, not the support count. |
| Label-N contrasts as headlines | Zero by construction. Keep as a floor check. |
| P2 mixed model | Did not converge on Qwen and gave boundary warnings on Llama. Mention in one sentence. |
| P3 "repeated practice increases reliance" | A confidence artefact (see 6a). Report it as the lesson, not the finding. |
| P3 capital dose study, reliance-depth / layer-skipping | Inconclusive or tangential to the question. |
| P4 herding / pinning / jamming / omelettes (Qwen, mostly 1 seed, many iterated variants) | Heavy forking paths, and it answers a different question (can you *engineer* a monitorable slot?). It contains one result that fits the theme (v7: a herded slot that the J-lens reads at 1.00 (and a refit lens at 0.97+) but whose ablation changes nothing, also on antonyms). If you want a P4 section, use that as a one-paragraph "decoy" example, flagged single-seed. |
| P4 gradient routing (secrets, eval awareness), emergent misalignment | Interesting, but a separate paper about behaviour removal. EM was inconclusive. Eval-awareness routing (3 seeds) could be a future-work sentence. |
| Introspection, sum-binding, chain-binding | No written-up results found on the branch. |

---

## 4. Weak points a careful reader will spot, and the pre-emptive answer

1. **"In R the swap just promotes token X."** Lead with T arms and the answer-swap control (§4).
2. **"Your N arm can't move by design."** Agreed. Report A and N_assoc as the baselines (§3).
3. **"The A arm's counterfactual answer isn't well defined."** Acknowledge it. Cite the patch-mediation result (big total effect, small J-share) as converging evidence.
4. **"Overall SUPPORTED rests on F5."** Say it before they do (§5).
5. **"Tiny models, final-block lenses."** State as scope. Note the ordering replicates across two architectures, including Qwen's hybrid linear attention.
6. **"Is the scrambled-training bypass natural?"** No, it's a positive control. Say what it does and does not show (§6c).
7. **Forking paths in P3/P4.** Only cite pre-registered or multi-seed results in the main text. Name the rest as exploratory.

---

## 5. Before writing: short to-do list (ranked by value / cost)

1. **Merge `p3-p4` into `main`,** or at least move the P3 results the report cites. The report should point to one repo state.
2. **Recompute the P2 headline table with A and N_assoc baselines,** and add T−A for F1. This is a script-only change to the analyser output; no GPU needed.
3. **Make Figure 1** from `scripts/p2_figures.py` (readout vs swap by arm), with F1 and F2 on both models.
4. **Confirm the P3 Study 1 normalised re-analysis is in the repo** (`geography_scale_reanalysis.json`). Cite effect ÷ gap as the primary P3 number.
5. **Lie-to-the-lens:** run 2 more seeds of `none`, `jstale_lam1`, `jrefit_lam1` and `probe_lam1` if there is budget. With 3 seeds, C7 is a nice short section: lens-trained decoys transfer to every Jacobian lens and the logit lens, a linear probe keeps 0.77–0.90 true reads, and the cost is task accuracy 0.90 → 0.68–0.76. Without the seeds, put it in the appendix.
6. **Optional, cheap:** rerun the final-token patch for Qwen over L15–28, so the mediation result has a second model.

---

## 6. Figure and table list

- **Fig. 1:** F1 (and F2) swap shift by arm vs cue readout by arm, both models. *(core)*
- **Table 1:** the controls: random swap, answer-swap, lens agreement, for F1/F2/F6.
- **Fig. 2:** R-arm validity gate across all 9 families, a "where the instrument works" bar chart with the 0.3-logit line.
- **Fig. 3:** P3 positive control panel (base / SFT / scrambled).
- **Box:** two measurement lessons: log-prob at ceiling (P1 → P1b) and raw logits under training (P3).
- Appendix: forest plot, P0 tables, ablation post-mortem.
