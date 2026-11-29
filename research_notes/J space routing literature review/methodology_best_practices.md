# Methodological Best Practices for Lens-Readout and Subspace-Ablation Interpretability Experiments

Scope: guidance for (a) Jacobian-lens (J-lens) readouts testing whether an intermediate concept is present, and (b) ablations of the J-space testing causal necessity, across 8-10 task families with pre-registered predictions on ~8B open models (Llama-3.1-8B, Qwen).

Verification note: items marked [fetched] were checked against the primary page in this session. Items marked [known ref] are standard references cited from prior knowledge whose URL and existence I am confident of, but whose specific content was not re-read in this session. The report writer should treat [known ref] details as lower-confidence.

---

## 0. Background: the Jacobian lens and J-space (what is being evaluated)

### Takeaway
The J-lens maps a layer-l residual vector through the corpus-averaged Jacobian E[dh_final/dh_l] and then the model's own unembedding. "J-space" in the origin paper is the set of sparse non-negative combinations of J-lens vectors. The origin paper's own ablation design (top-k=10 directions per position, projection zeroed, answer tokens spared, random-direction control) is the natural template to pre-register against.

### Cited Findings
- Definition: `lens_l(h) = unembed(J_l @ h)`, `J_l = E[∂h_final/∂h_l]`, averaged over prompts, source positions and all current and future target positions in generic web text. Reference implementation `jlens` (Apache-2.0, unmaintained) supports `jlens.fit` and `JacobianLens.from_pretrained`. Examples use Qwen, and "other HuggingFace decoders adapt cleanly" [fetched] — [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens)
- Lens fitting: the paper used 1000 sequences x 128 tokens. Quality "saturates quickly", and about 100 prompts is usable [fetched] — [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens)
- Origin paper: Gurnee, Sofroniew, et al. (Anthropic, corresponding author Jack Lindsey), "Verbalizable Representations Form a Global Workspace in Language Models" [fetched] — [transformer-circuits.pub/2026/workspace](https://transformer-circuits.pub/2026/workspace/index.html). arXiv listing: [2607.15495](https://arxiv.org/pdf/2607.15495)
- J-space is defined as points expressible as a sparse non-negative combination of J-lens vectors, decomposed by gradient pursuit (typically k up to 25). The J-space component "usually accounts for at most about 10% of activation variance" [fetched] — [Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)
- Their J-space ablation: at each position across a band of layers, the top k=10 J-lens directions are identified and the residual projection onto each is zeroed. Tokens in the clean top-10 output are not ablated, "so the test targets internal reasoning rather than report". There are three strengths (light, medium, heavy) by layer range, and a random-direction ablation at the medium range serves as a control [fetched] — [Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)
- Other interventions: steering (add a J-lens vector), projection (remove it), coordinate-swap patching (exchange two concepts' lens coordinates, keeping the orthogonal component), and clamping J-lens coordinates to clean values to test whether non-J-space effects are mediated through J-space [fetched] — [Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)
- Readout metrics used: rank of target tokens (top-1 / top-k membership), Spearman correlation between lens and output ordering, top-k accuracy vs actual next token, top-1 autocorrelation vs a shuffled-position null, and task success with Wilson 95% CIs [fetched] — [Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)
- Controls used: no-instruction baselines, paired-question protocols (identical stimulus, only the question differs), matched-norm perturbation controls, swaps on intermediates vs swaps on answers (to rule out "smuggled answer content"), and a story-writing control for general degradation. Bare mention of a concept can prime it (appendix) [fetched] — [Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)
- Stated limitations: the lens covers only single-token vocabulary items (multi-token concepts are missed), decompositions are non-unique (overcomplete), early-layer readouts are noisy (the "workspace band may be partly a lens artifact"), number words are weakly represented, findings can be phrasing-dependent, and heavy ablation reduces coherence [fetched] — [Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)
- Main models were Claude Sonnet/Haiku/Opus 4.5. Open-source J-lens readouts are described as available on Neuronpedia [fetched] — [Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)
- Follow-ups exist on J-lens theory ([2610.31955](https://arxiv.org/pdf/2610.31955), [2608.25347](https://arxiv.org/pdf/2608.25347)), Mamba ([2609.32102](https://arxiv.org/pdf/2609.32102)), and a two-lens viewer ([2611.13322](https://arxiv.org/pdf/2611.13322)). Seen in search results only, not read — [search snapshot](https://arxiv.org/pdf/2608.25347)

### Inferences
- Because the origin study used Claude models, results on Llama-3.1-8B or Qwen are a replication or extension. Lens fit quality on 8B models should be validated before the main study, for example by checking top-k agreement with the final output at late layers.
- The "spare clean top-10 output tokens" trick is essential. Without it, J-space ablation trivially removes the answer and confounds "intermediate needed" with "output suppressed".

### Gaps
- I did not read the paper's appendix on lexical priming or its exact rank thresholds (page truncated at 100k of 336k characters).

---

## 1. Ablation design (zero / mean / resample / projection-out; illusions; controls; self-repair; metrics)

### Takeaway
Prefer distribution-preserving interventions (resample or mean over a matched reference distribution, or projection to the mean coordinate) over zero ablation. Separate necessity (noising) from sufficiency (denoising). Use logit difference or logprob difference as the primary continuous metric, and always compare against matched-dimensionality random-subspace ablations and a general-degradation control. Remember that ablation-based faithfulness numbers are strongly method-dependent and that self-repair biases ablation effects downward.

### Cited Findings
- Noising (patch corrupt into clean) tests necessity and tends to find the full circuit. Denoising (patch clean into corrupt) tests sufficiency and finds only a cross-section. The two are not symmetric [fetched] — [Heimersheim & Nanda 2024](https://arxiv.org/html/2404.15255v1)
- "Use activation patching instead of ablations" in most situations. Zero ablation has no special meaning, mean ablation is "slightly more principled than zero ablating", and resample ablation equals noising. Corrupted-prompt methods push the model less off distribution [fetched] — [Heimersheim & Nanda 2024](https://arxiv.org/html/2404.15255v1)
- Metrics: "Where they disagree, we personally trust logit difference (or equivalently logprob difference) the most". Check individual answer logits, because logit diff can rise when the wrong answer drops. Probability is nonlinear and gives "overly sharp" plots. Logprob saturates. Discrete metrics (accuracy, rank, top-k) miss partial effects, so "use continuous metrics". KL is useful but tracks unwanted changes. Use several metrics, since agreement is stronger evidence [fetched] — [Heimersheim & Nanda 2024](https://arxiv.org/html/2404.15255v1)
- Use narrow corruptions for exploratory work and a wide prompt distribution varying all hypothesised variables for confirmatory work. Store results in one table, "a column per metric and row per patching experiment" [fetched] — [Heimersheim & Nanda 2024](https://arxiv.org/html/2404.15255v1)
- Backup components (Hydra effect) make ablated components look less important. In cited work, backups compensated about 0.7x of the original effect [fetched] — [Heimersheim & Nanda 2024](https://arxiv.org/html/2404.15255v1). Original Hydra paper [known ref] — [McGrath et al. 2023, "The Hydra Effect"](https://arxiv.org/abs/2307.15771). Self-repair analysis [known ref] — [Rushing & Nanda 2024, "Explorations of Self-Repair in Language Models"](https://arxiv.org/abs/2402.15390)
- Gaussian noising (GN) vs symmetric token replacement (STR): GN peaks are 2-5x higher but GN is suspected to be off distribution, and "STR and GN produce inconsistent discovery results". "We recommend STR whenever possible" [fetched] — [Zhang & Nanda 2023](https://arxiv.org/html/2309.16042v2)
- "We generally recommend avoiding using probability as the metric". Probability "must fail to detect negative model components". "We find logit difference a convincing metric"; KL "can be a reasonable metric" [fetched] — [Zhang & Nanda 2023](https://arxiv.org/html/2309.16042v2)
- Sliding-window (multi-layer) patching gives at least 20% more peak effect but reflects joint, non-linear effects. "We recommend experimenting with single-layer patching first" [fetched] — [Zhang & Nanda 2023](https://arxiv.org/html/2309.16042v2)
- Subspace patching illusion: a subspace intervention can change output by "activating a dormant parallel pathway" through a direction that is causally disconnected in normal operation. This was shown on IOI and factual recall, and the paper links it to rank-1 fact editing vs localization mismatch. It is not fatal: it worked where prior circuit analysis located the feature [fetched] — [Makelov, Lange & Nanda 2023](https://arxiv.org/abs/2311.17030)
- Rebuttal: Makelov et al.'s definition of illusion is "too broad", and their detection would reject explanations they consider good. The illusions are argued to be artifacts of their training and evaluation setup [fetched] — [Wu, Geiger, Huang, Arora, Icard, Potts & Goodman 2024](https://arxiv.org/abs/2401.12631)
- Faithfulness metrics are "highly sensitive to seemingly insignificant changes in the ablation methodology" (resample vs noise, single vs multi-layer, logit diff vs prob, and others). Scores "reflect both the methodological choices of researchers and the actual components" [fetched abstract] — [Miller, Chughtai & Saunders 2024](https://arxiv.org/abs/2407.08734)
- Optimal ablation (OA) sets a component to the constant minimizing expected loss. It gives smaller, lower-loss circuits and is proposed as a principled baseline (NeurIPS 2024 spotlight) [fetched abstract] — [Li & Janson 2024](https://arxiv.org/abs/2409.09951)
- Projection-out / concept erasure: LEACE gives a closed-form least-squares erasure that prevents linear recovery of a concept while minimally changing representations [known ref] — [Belrose et al. 2023](https://arxiv.org/abs/2306.03819). Amnesic probing (INLP projection) is an earlier example of causal testing by projection, with a random-direction control of matched rank [known ref] — [Elazar et al. 2021](https://arxiv.org/abs/2006.00995)
- Causal scrubbing formalizes resample ablation under a hypothesis (resample from inputs the hypothesis says are equivalent) [known ref] — [Chan et al. 2022, LessWrong](https://www.lesswrong.com/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing)

### Inferences (actionable design)
- Primary J-space ablation: project-out the top-k J-directions, `h ← h − P(h − μ)` where `μ` is the mean of h over a reference corpus (mean-projection), rather than plain zeroing `h ← h − Ph`. Report zero-projection as a sensitivity analysis. This follows the "mean > zero" advice and the off-distribution concerns. Also consider resample-projection, which swaps in the J-coordinates from a matched control prompt (STR-style).
- Random-subspace controls should match: (i) k (number of directions), (ii) layer band and positions, (iii) the norm of the removed component, i.e. the fraction of activation norm removed, not just dimensionality. Use at least 20-100 random draws to form a null distribution. J-space directions are concept-aligned and may carry more norm than random directions, so random-k controls that remove less norm are too weak. The origin paper also used "matched-norm perturbation controls". Also add a "wrong-concept J-direction" control (ablate top-k J-directions for a different concept or family), which controls for semantic-but-irrelevant ablation.
- Specificity: pair each necessity test with a general-degradation measure (e.g. loss on held-out text, or performance on a control task without the intermediate). Report the ratio of target-task drop to control-task drop.
- Metric: pre-register logit difference (or logprob difference) between correct answer and a pre-specified foil as primary. Report accuracy and KL as secondary. Report the normalized recovery `(M_ablated − M_corrupt)/(M_clean − M_corrupt)` with its baseline defined in advance.
- Self-repair: ablation underestimates necessity. Ablate across the whole layer band at once (as Gurnee et al. did), and report single-layer results separately. A null single-layer effect is not evidence of non-necessity.
- Subspace illusion: because J-directions are derived from the unembedding/Jacobian rather than optimized on the task (unlike DAS), the Makelov dormant-pathway risk is lower for ablation. It applies more to steering or swap (add/patch) experiments. Still check that the ablated directions have non-trivial projection in clean runs, i.e. that they are actually used.

### Gaps
- I found no published guidance specifically on mean vs zero vs resample for J-space (Jacobian-derived) subspaces. The recommendations above are extrapolations.
- I did not verify a specific citation recommending numbers of random-subspace draws.

---

## 2. Readout metrics (rank, probability, reciprocal rank, candidate sets, tokenization, positions, thresholds, nulls, multiple comparisons)

### Takeaway
Use rank-based or log-probability readouts of a pre-specified candidate token set that includes all tokenization variants. Take the best (minimum) rank across variants. Pre-register positions, layer band and threshold. Calibrate false-positive rates on control prompts where the concept should be absent, using a permutation or shuffled-label null, and correct for layers x positions by aggregating to a single pre-registered statistic (e.g. max over band, or mean reciprocal rank over band) rather than testing every cell.

### Cited Findings
- Heimersheim & Nanda warn that discrete metrics (rank, top-k, accuracy) miss partial effects and recommend continuous metrics [fetched] — [Heimersheim & Nanda 2024](https://arxiv.org/html/2404.15255v1)
- The J-lens origin paper reads out via full-vocabulary rank (slice pages show top-1 token plus rank). Its main metrics are rank, top-k membership and Spearman ordering [fetched] — [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens); [Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)
- The J-lens is single-token-only, so multi-token concepts are missed [fetched] — [Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)
- Wendler et al. design prompts with a "unique correct single-token continuation" and compare probability of English vs input-language variants of the same concept across layers. This is a template for candidate-set readouts with language/tokenization variants [fetched abstract] — [Wendler et al. 2024, "Do Llamas Work in English?"](https://arxiv.org/abs/2402.10588)
- The logit lens and tuned lens: the tuned lens trains per-layer affine translators and reports that the logit lens is biased and brittle on some models (e.g. early layers). This is the canonical "lens validation" paper [known ref] — [Belrose et al. 2023, "Eliciting Latent Predictions with the Tuned Lens"](https://arxiv.org/abs/2303.08112); [nostalgebraist 2020, "interpreting GPT: the logit lens"](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)
- Multi-token or richer readouts: Patchscopes decode a hidden state by patching it into a separate inspection prompt and generating, which handles multi-token entities [known ref] — [Ghandeharioun et al. 2024](https://arxiv.org/abs/2401.06102)
- Latent multi-hop reasoning studies are close analogues of "is the intermediate (bridge entity) present". They use entity-recall scores and consistency, with controls [known ref] — [Yang et al. 2024, "Do LLMs Latently Perform Multi-Hop Reasoning?"](https://arxiv.org/abs/2402.16837); [Biran et al. 2024, "Hopping Too Late"](https://arxiv.org/abs/2406.12775)
- Probing selectivity: compare against control tasks to make sure the readout reflects the representation rather than readout capacity [known ref] — [Hewitt & Liang 2019, "Designing and Interpreting Probes with Control Tasks"](https://arxiv.org/abs/1909.03368)

### Inferences (actionable design)
- Candidate set per concept: for each concept word, enumerate `{w, " "+w, W, " "+W, ALLCAPS, plural/inflection}` and keep variants that tokenize to a single token in each model's tokenizer (Llama-3 and Qwen tokenizers differ, so build the set per model). Metric = min rank (or max logprob, or logsumexp of probs) over variants. Pre-register the variant rules, not the variant lists after looking.
- Multi-token concepts: (a) exclude them, which is pre-registered and reported as a limitation; (b) use the first token only, but then also include a first-token control set because first tokens are shared and inflate hits; or (c) use a Patchscope-style generative readout as a secondary measure.
- Primary readout statistic: reciprocal rank (1/rank) or log-rank of the target set, aggregated (mean or max) over a pre-registered layer band and position set. Report the threshold-free statistic as primary and a thresholded "present = rank ≤ K" (K pre-registered, e.g. 10 or 100) as secondary. Rank is robust to softmax-temperature differences across layers, while probability is not comparable across layers.
- Positions: pre-register a small set (e.g. final token, last token of the source entity or operand, first token of the question) based on task structure. Exploring positions on a held-out pilot set is fine, but freeze them before the confirmatory set.
- Null and false-positive rate: (1) the same target-concept set read out on control prompts where the concept is not implied (matched in length and format), (2) a shuffled-target null (read out a different item's concept in the same prompt), (3) a frequency-matched random-word baseline. Report the FPR at the chosen K and the AUROC of target-vs-null rank distributions. Frequent and generic tokens rank high everywhere, so a per-token baseline rank (median rank of that token over a neutral corpus) should be subtracted or used to normalize.
- Multiple comparisons over layers x positions: avoid per-cell tests. Use a single pre-registered summary, or max-statistic permutation testing (permute condition labels, take the max over cells each time) for family-wise control. Use Benjamini-Hochberg across task families if per-family tests are reported.

### Gaps
- I found no published FPR calibration specifically for the J-lens. The origin paper notes early-layer noise but I did not see a formal null calibration.
- I did not verify a citation for max-statistic permutation in interpretability. This is standard neuroimaging practice (Nichols & Holmes 2002) and I did not fetch it.

---

## 3. Prompt confounds (lexical priming, length matching, minimal pairs, counterfactual datasets, behavioural filtering)

### Takeaway
The biggest readout confound is the concept word (or close associates) appearing in the prompt. The biggest ablation confound is general degradation. Use minimal pairs differing only in whether the intermediate is implied, matched in length and tokens. Use RAVEL/CounterFact-style counterfactuals. Report results on all items, with correct-only as a pre-registered secondary analysis, because filtering on correctness conditions on a post-treatment variable.

### Cited Findings
- The J-lens paper notes that a bare mention of a concept can prime it, and uses paired-question protocols (identical stimulus, different question) and no-instruction baselines [fetched] — [Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)
- Corruptions should change only the variable of interest. Zhang & Nanda recommend STR (swap with a token of the same type) over noise, which implies minimal-pair corrupt prompts with matched token counts [fetched] — [Zhang & Nanda 2023](https://arxiv.org/html/2309.16042v2)
- RAVEL benchmark: tests whether interpretability methods disentangle entity attributes (e.g. city→country vs city→language) using interchange interventions. The proposed MDAS method is evaluated with Cause and Isolate scores, i.e. does intervening change the target attribute and leave others intact [known ref] — [Huang et al. 2024, RAVEL](https://arxiv.org/abs/2402.17700)
- CounterFact: a dataset of counterfactual factual-recall statements with paraphrase and neighborhood prompts for testing specificity and generalization [known ref] — [Meng et al. 2022, ROME](https://arxiv.org/abs/2202.05262)
- Interpretability illusions arise when a direction's interpretation is derived from a narrow dataset and does not generalize to other datasets [known ref] — [Bolukbasi et al. 2021, "An Interpretability Illusion for BERT"](https://arxiv.org/abs/2104.07143)

### Inferences (actionable design)
- Lexical priming: for each family, build (i) a target condition where the intermediate is implied but never stated, (ii) a priming control where the concept word appears in the prompt but is not the intermediate (e.g. as a distractor), and (iii) a neutral control. Automatically check, per model tokenizer, that no candidate-set token or obvious sub-token appears in the target prompt. Also check close associates, since the lens may read out associates via surface association.
- Minimal pairs: target and control prompts differ by one substitution with equal token length, so position indices align and layer-position cells are compared like-for-like. When lengths must differ, align on semantically defined anchor positions, not absolute indices.
- Behavioural filtering: restricting to items the model answers correctly selects items where the intermediate is more likely represented, which inflates readout hit rates. In ablation it creates ceiling effects. Pre-register: primary = all items, with correctness as a covariate or moderator. Secondary = correct-only. Report both, plus a 2x2 (correct/incorrect x concept present/absent) to show whether readout predicts correctness.
- Counterfactual and decoy items: include items where the "obvious" intermediate is wrong (a counterfactual premise). If the lens reads out the counterfactual-consistent intermediate, that is stronger evidence than reading out a memorized association.

### Gaps
- I found no published quantitative estimate of selection-bias magnitude from correctness filtering in interpretability. This is a reasoned inference, not a cited finding.

---

## 4. Statistics (mixed-effects, bootstrap, power, effect sizes, per-family reporting)

### Takeaway
Treat items (prompts) and task families as random effects. Fit item-level outcomes with condition fixed effects and random intercepts and slopes by family and item template. Use hierarchical (cluster) bootstrap over families and items for CIs. Plan item counts with simulation-based power analysis from a pilot. Report per-family estimates with CIs alongside the pooled estimate.

### Cited Findings
- The J-lens paper reports task success rates with Wilson 95% CIs [fetched] — [Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)
- "Keep it maximal": confirmatory mixed models should include the maximal random-effects structure justified by the design (random slopes for within-item manipulations), otherwise Type I error inflates [known ref] — [Barr, Levy, Scheepers & Tily 2013](https://doi.org/10.1016/j.jml.2012.11.001)
- NLP studies are often underpowered. The authors recommend power analyses (including simulation) before experiments [known ref] — [Card et al. 2020, "With Little Power Comes Great Statistical Responsibility"](https://arxiv.org/abs/2010.06595)
- Guidance on significance testing choices in NLP (paired tests, bootstrap, permutation) [known ref] — [Dror et al. 2018, "The Hitchhiker's Guide to Testing Statistical Significance in NLP"](https://aclanthology.org/P18-1128/)

### Inferences (actionable design)
- Model: `logit_diff ~ condition * ablation_type + (1 + condition | family) + (1 + condition | item_template)`, with lme4 or statsmodels/pymer4. For binary "present at rank ≤ K", use a GLMM (binomial). With only 8-10 families, family-level random slopes are weakly identified, so also report a fixed-family model or a Bayesian (brms) model with weakly informative priors as a robustness check.
- CIs: use a two-level bootstrap (resample families, then items within family) for pooled effects, and an item bootstrap within family for per-family effects. Do at least 2,000 resamples.
- Effect sizes: report raw logit-diff change (interpretable units), normalized recovery fraction, Cohen's d for paired item differences, and for readouts the AUROC of target-vs-control rank distributions.
- Power: simulate from pilot variance components. As a rule of thumb, paired within-item designs with d ≈ 0.5 need about 35 items per family for 80% power at α = 0.05 (standard paired t-test calculation). Plan 50-100+ items per family to allow per-family tests after correction.
- Per-family reporting: a forest plot with all families, including failures. Pre-register what counts as the hypothesis holding overall (e.g. pooled effect > 0 and ≥ X of N families individually significant in the predicted direction).

### Gaps
- I found no interpretability-specific paper that recommends mixed-effects models with family random effects. The recommendation comes from psycholinguistics (Barr et al.) and NLP statistics (Card et al., Dror et al.).

---

## 5. Pre-registration, research-process guidance, and evaluating methods against ground truth

### Takeaway
There are lightweight ML pre-registration templates (Hofman et al. 2023, van Miltenburg et al. 2021), and the GDM team's 2025 "pragmatic interpretability" shift emphasizes proxy tasks with empirical feedback. Validate the lens and the ablation against known ground truth, such as planted intermediates, compiled models (tracr), InterpBench, MIB and auditing games, before interpreting the main results.

### Cited Findings
- Pre-registration for predictive modeling: proposes a lightweight template and reports a qualitative study with ML researchers. Some participants "might otherwise have produced biased out-of-sample estimates". Pre-registration "is not a panacea" [fetched abstract] — [Hofman, Chatzimparmpas, Sharma, Watts & Hullman 2023](https://arxiv.org/abs/2311.18807); discussion: [Hullman blog](https://statmodeling.stat.columbia.edu/2023/12/06/exploring-pre-registration-for-predictive-modeling/)
- "Preregistering NLP research" (NAACL 2021 Best Thematic Paper) presents preregistration questions per study type and argues for registered reports [fetched abstract] — [van Miltenburg, van der Lee & Krahmer 2021](https://aclanthology.org/2021.naacl-main.51); counterpoint discussion: [A Two-Sided Discussion of Preregistration of NLP Research](https://arxiv.org/abs/2302.10086)
- Nanda's "A Pragmatic Vision for Interpretability" (Dec 2025) describes the GDM mech-interp team's pivot from ambitious reverse-engineering to pragmatic work anchored by a "North Star" goal and a proxy task that gives empirical feedback [fetched via search summary] — [Alignment Forum](https://www.alignmentforum.org/posts/StENzDcD3kpfGJssR/a-pragmatic-vision-for-interpretability); talk: [FAR.AI session](https://far.ai/events/sessions/neel-nanda-our-pivot-to-pragmatic-interpretability)
- Auditing games: teams audit a model trained with a hidden objective, which gives a ground-truth evaluation of interpretability tools [known ref] — [Marks et al. 2025, "Auditing Language Models for Hidden Objectives"](https://arxiv.org/abs/2503.10965)
- Compiled transformers with known algorithms (tracr) give ground truth for evaluating interpretability methods [known ref] — [Lindner et al. 2023](https://arxiv.org/abs/2301.05062). InterpBench offers semi-synthetic transformers with known circuits [known ref] — [Gupta et al. 2024](https://arxiv.org/abs/2407.14494). MIB is a benchmark for circuit localization and causal-variable localization [known ref] — [Mueller et al. 2025](https://arxiv.org/abs/2504.13151)
- Open problems review covering validation of interpretability methods [known ref] — [Sharkey et al. 2025](https://arxiv.org/abs/2501.16496)

### Inferences (actionable design)
- Pre-registration contents (adapting Hofman et al. and van Miltenburg et al. to this study):
  - hypotheses per family with directional predictions;
  - models and checkpoints (exact HF revision hashes);
  - lens fitting corpus and seed;
  - candidate-set construction rules;
  - positions, layer band and K;
  - primary and secondary metrics;
  - ablation spec (k, layers, mean vs zero projection, spared output tokens) and controls (random matched-norm subspaces, wrong-concept directions, degradation task);
  - inclusion and exclusion rules (correctness filtering as secondary);
  - statistical model, α and correction;
  - item counts with power justification;
  - decision rules for "supported / not supported / inconclusive";
  - an explicit exploratory-vs-confirmatory split, with a held-out confirmatory item set generated before any analysis.
  - Host on OSF (osf.io/registries; the "OSF Preregistration" template) or as a timestamped commit or hash in the repo.
- Ground-truth validation of the lens: (1) planted intermediates: fine-tune or prompt the model on tasks where the bridge concept is known (e.g. synthetic two-hop facts with novel entities) and measure lens hit rate (sensitivity) vs control (FPR); (2) cases where the intermediate is provably absent (e.g. the answer is copyable from context) as negatives; (3) check that J-space ablation hurts planted-intermediate tasks more than copy tasks.
- "Pragmatic" framing: define a proxy task where the method must make a correct prediction (e.g. predict which items fail under ablation from readout strength) so that success is measurable rather than narrative.

### Gaps
- I found no pre-registered mechanistic-interpretability study in this search. I could not confirm that one exists. The report writer should state that this appears rare or novel, not that none exist.
- I did not fetch the full text of Nanda's "How to do mech interp research" posts in this session.

---

## 6. Practical tooling (TransformerLens, nnsight, pyvene on Llama-3.1-8B / Qwen)

### Takeaway
For J-lens work, the `jlens` reference package wraps HF models directly. For ablations and hooks on 8B models, nnsight (works on native HF modules, remote execution via NDIF) or pyvene (declarative interventions, including subspace and DAS) are the most direct. TransformerLens offers convenient hook points but re-implements models, so numerical parity with HF should be checked.

### Cited Findings
- `jlens.from_hf(hf_model, tokenizer)` wraps a HuggingFace model, and `lens.apply(model, prompt, positions=[...])` returns per-layer lens logits. `fit()` can be parallelized over prompt slices and merged with `JacobianLens.merge()` [fetched] — [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens)
- pyvene: a library for declarative, composable interventions (including trainable subspace interventions) on PyTorch/HF models [known ref] — [Wu et al. 2024, pyvene](https://arxiv.org/abs/2403.07809); [GitHub](https://github.com/stanfordnlp/pyvene)
- NNsight and NDIF: intervention-graph access to the internals of HF models, with remote execution for large models [known ref] — [Fiotto-Kaufman et al. 2024](https://arxiv.org/abs/2407.14561); [nnsight.net](https://nnsight.net/)
- TransformerLens: a hooked re-implementation of many open models with `HookPoint`s for activation patching [known ref] — [TransformerLens GitHub](https://github.com/TransformerLensOrg/TransformerLens)

### Inferences
- Because the J-lens is fit on the HF model, do ablations on the same HF model (nnsight forward hooks or plain `register_forward_hook` on `model.model.layers[i]`) to avoid HF-vs-TransformerLens numerical mismatch (TransformerLens applies weight processing such as LayerNorm folding by default).
- For ablation: hook the residual output of decoder layers in the pre-registered band, compute top-k J-directions per position (excluding clean top-10 output tokens), and apply mean-projection. Cache clean runs for resample variants. Use bf16 for the forward pass, but compute projections in fp32.

### Gaps
- I did not verify current (2026) model-support lists for TransformerLens with Llama-3.1-8B or Qwen3 in this session. Check the repo's model table directly.
