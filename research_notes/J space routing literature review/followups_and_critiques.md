# Follow-ups, Replications, Extensions and Critiques of Gurnee et al. (2026) "Verbalizable Representations Form a Global Workspace in Language Models" (J-lens / J-space), through 2026-11-29

Scope notes: "Verified" means I fetched the primary page (LessWrong / arXiv abstract / HF / GitHub / transformer-circuits) and the claim came from that page's content. "Uncertain" means it came only from a search snippet, a secondary summary, or a page that was truncated or ambiguous. All fetches were made on 2026-11-29. Numbers are as the authors reported them. I did not re-run anything.

Original paper (for reference): Gurnee et al., "Verbalizable Representations Form a Global Workspace in Language Models", Transformer Circuits, July 2026 — https://transformer-circuits.pub/2026/workspace/ ; arXiv 2607.15495 — https://arxiv.org/abs/2607.15495 ; code github.com/anthropics/jacobian-lens (code location per search snippet, uncertain). LessWrong crosspost: https://www.lesswrong.com/posts/3PaLrzxagpbnNtPLT/a-global-workspace-in-language-models (not fetched).

---

## Q1. J++ Lens (Ayonrinde & Lindsey): what is it, how is faithfulness measured, how much better than J-lens, which failure modes does it fix?

### Takeaway
J++ is a drop-in replacement for the J-lens: still one linear map per layer. It (a) fits separate "expert" Jacobians on k-means clusters of activations and combines them with learned weights ("Jacobian filtering"), (b) uses the R-lens LRP backward pass, and (c) drops non-semantic tokens from the readout vocabulary. On Qwen3.6-27B it raises recall@10 of intermediate variables from 35.7% (J-lens) to 55.2%, with a median relative uplift of about +64% across six models, and modestly improves causal intermediate-swap success (59.7% vs 49.3%). VERIFIED.

### Cited Findings
- Authors and venue: Kola Ayonrinde (Anthropic Fellows Program) and Jack Lindsey (Anthropic). Posted on LessWrong 8 Oct 2026, also announced in the Transformer Circuits October 2026 update — [LessWrong/GreaterWrong](https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr); [TC Oct update](https://transformer-circuits.pub/2026/october-update/)
- Method, part 1, Jacobian filtering: each layer's activations are split into 8 k-means clusters, and one averaged "Expert Jacobian" is fit per cluster. The experts are combined by a weighted average whose weights are learned on a small dev set, and poorly performing experts get zero or negative weight. Motivation: the plain J-lens averages in noisy gradients from some positions, which corrupt the result — [J++ post](https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr)
- Method, part 2, LRP backward pass (taken from R-lens): the LN-rule is applied to residual normalisation and the identity and half rules to gated MLPs, with the plain gradient elsewhere, including attention — [J++ post](https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr)
- Method, part 3, readout filtering: 6,116 tokens with no letter or digit are removed from the readout vocabulary. There is no added inference cost — [J++ post](https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr)
- Faithfulness has two parts:
  - Readout evals: recall@10 of the expected intermediate variable on five latent-variable tasks (multihop, multilingual, typo, association, poetry), checked at seven layers.
  - Causal evals: an "intermediate-swap" task testing whether lens vectors act as the variables when patched in.
  — [J++ post](https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr)
- Results:
  - Qwen3.6-27B: recall@10 is 55.2% for J++, 35.7% for J-lens and 37.7% for R-lens.
  - Median relative uplift across six models: +63.5% over J-lens and +42.2% over R-lens.
  - DeepSeek-V4-Flash: 61.4% vs 30.5%.
  - Causal swap (67 trials): 59.7% for J++, 49.3% for J-lens and 50.7% for R-lens.
  — [J++ post](https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr)
- Ablation: removing Jacobian filtering costs 11.7 pp (about 60% of the gain), removing LRP costs 6.6 pp, and removing readout filtering costs 2.9 pp — [J++ post](https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr)
- J-lens failure modes addressed:
  - Coherent readouts appear mainly in the later half of layers. In one example, "heart" / "four chambers" appear at layer 24 with J++ vs layer 40 with J-lens.
  - Many expected intermediates are never surfaced.
  - Gradient norms explode toward early layers, which the authors read as accumulated noise.
  - Punctuation and other non-semantic tokens crowd the readouts.
  — [J++ post](https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr)
- Models and fitting: Qwen3.6-27B (main), plus Qwen3.5-9B, Gemma 4 31B, Olmo 3 32B, Qwen3.5-122B-A10B and DeepSeek-V4-Flash. Lenses are fit on 64 sequences of 128 tokens from WikiText-103. The authors refit their own J-lens for Qwen3.6-27B because the released one underperformed — [J++ post](https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr)
- Stated limitations:
  - Single-token readouts only, and results depend on the tokenizer (e.g., multi-digit numbers are invisible on Qwen).
  - The eval ceiling is unclear, because models may shortcut without representing intermediates.
  - Poetry stays at 5% or below for all lenses.
  - The causal eval uses few trials.
  - Usefulness for monitoring is unclear.
  — [J++ post](https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr)
- The post also applies J++ to a "retrieve-then-suppress" hypothesis about concept suppression and reports that the pattern is much clearer with J++ — [J++ post](https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr)
- Resources: code at github.com/safety-research/jpp_lens, lenses at huggingface.co/koayon/jpp-lenses, and a Neuronpedia demo — [J++ post](https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr)
- Community J++ lenses exist for both of our models: Llama-3.1-8B-Instruct (recall@10 52.7%) and Qwen3.5-4B (recall@10 57.2%), both fitted by "bubskee" and marked as self-reported rather than re-run — [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens)

### Inferences
- Implication for our project: J++'s headline gain is earlier and more complete surfacing of intermediates. This directly confounds any "when does the intermediate appear" (layer-onset) measurement made with J-lens alone. A layer-onset difference between instructed and automatic conditions that shows up under J-lens but disappears under J++/R-lens may be a lens artifact (early-layer gradient noise) rather than a routing difference. Report onset layer under all three lenses and treat agreement as the robustness criterion.
- J++ was fit on a dev set of the same task families (multihop etc.) used to learn the expert weights. Check that our evaluation prompts do not overlap that dev set, or the J++ robustness check is partly circular.
- Readout filtering removes non-alphanumeric tokens. This matters if any of our intermediates are symbols or operators.

### Gaps
- The final ~9k characters of the post (likely appendix/comments) were not read. I did not inspect the jpp_lens GitHub repo directly.
- The community recall@10 numbers for Llama-3.1-8B-Instruct and Qwen3.5-4B are self-reported and were not independently verified.

---

## Q2. R-lens (Blank, Bhatia, Nanda)

### Takeaway
R-lens fits the J-lens with layer-wise relevance propagation (LRP) rules in the backward pass. It surfaces intermediates many layers earlier, produces fewer "trash tokens", and its directions are more causally important under ablation. The gain grows with model scale and fails to appear on the two smallest models tested. VERIFIED.

### Cited Findings
- Authors and date: Camila Blank, Agam Bhatia and Neel Nanda, posted 5 Aug 2026 on LessWrong and the Alignment Forum — [R-lens post](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9)
- Method: the forward pass is unchanged, and stop-gradients implement three LRP rules (from Relevance Patching):
  - LN-rule: the norm denominator is treated as constant.
  - Identity-rule: the nonlinear factor of GELU/SiLU is detached.
  - Half-rule: relevance is split evenly across a gate's two branches.
  Attention and linear layers are untouched. For MoE models, routing is frozen. The cost is negligible — [R-lens post](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9)
- Diagnosis: early-layer J-lens readouts are dominated by "trash tokens". The authors attribute this to error accumulated over many backward layers, i.e., the lens degenerates at those depths, rather than early layers lacking verbalizable content — [R-lens post](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9)
- Evaluation:
  - Pass@10 on five categories (multihop, multilingual, association, typo, poetry), filtered to prompts the model answers correctly.
  - Ablation (projecting out lens directions) on 30 multihop questions, judged by GPT 5.4 nano.
  - Linear probes as an earliest-layer "upper bound", plus CKA and MLP-gain analyses.
  — [R-lens post](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9)
- Results:
  - R-lens beats J-lens on pass@10 for all models except the two smallest (one dense, one MoE). The gain is largest for DeepSeek-V4-Flash.
  - Examples: "Japan" appears at layer 2 vs 14 for a sushi prompt, "basketball" at layer 4 vs 20, and "Italy" reaches rank 1 near layer 5 for "Verona" where J-lens ranks it above 1000.
  - R-lens ablations hurt accuracy more than J-lens ablations on nearly all models.
  - CKA on Qwen3.6-27B shows about 2–3 bands for R-space vs 4–5 for J-space.
  — [R-lens post](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9)
- Limitations and comments:
  - The authors frame R-lens as mainly useful for tracking computation across layers, since most concepts also appear later where J-lens works.
  - StellaAthena warns that "what the model thinks at layer K" metrics can be gamed by reading out later-layer information.
  - Another commenter asks whether trash tokens come from untrained vocabulary rows.
  — [R-lens post](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9)
- Lenses are released at huggingface.co/camilablank/workspace-lenses — [R-lens post](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9). Community R-lenses exist for Llama-3.1-8B-Instruct and Qwen3.5-4B — [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens)
- Independent check: in Zeisler's replication, R-lens was nearly identical to J-lens on Qwen3.6-27B. On Gemma 3 27B it gave larger causal effects (12/28 top-1 flips vs 2/28) — [Zeisler post](https://www.lesswrong.com/posts/pnDjvdo6cX2H7Ddsy/is-the-j-space-a-global-workspace-for-multi-hop-reasoning-an)

### Inferences
- R-lens's advantage shrinks or reverses at small scale. Our models (8B and 4B) sit at the small end, so R-lens may not dominate J-lens there. The robustness check should report it rather than assume it is better.
- StellaAthena's point maps directly onto our "when" question. A lens that reads an intermediate at layer K may be reading content that will only be computed later (the Jacobian is about future effect). Layer-onset claims need a causal check, such as a swap or ablation at layer K, not just readout rank.

### Gaps
- Per-model numeric pass@10 values appear only in figures. I don't know which "two smallest" models failed.

---

## Q3. "J-Lens: A Failed Replication on GPT-2"

### Takeaway
On GPT-2 small and medium, a beginner's independent port of the J-lens lost to the plain logit lens at almost every layer, on both current-token-rank and future-token metrics, even after stress tests. The likely causes are GPT-2's peculiarities (weight tying, massive activations, a logit lens that already works well) and a small sample. VERIFIED.

### Cited Findings
- Author and date: Nelith Bandularatne (self-described beginner, AI-assisted code), 7 Sep 2026 — [post](https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk)
- Verification: setting J to the identity reproduces the logit lens exactly, and a float64 gradient check gives a max relative error of 8.4e-07 — [post](https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk)
- Metric A (rank of the model's top-1 token, 60 held-out prompts):
  - GPT-2 small: J-lens loses at all 11 layers.
  - GPT-2 medium: J-lens wins 1 of 23 layers (221 vs 220).
  — [post](https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk)
- Metric B (future tokens p+1..p+5 at layer 9): J-lens is worse at every offset. On medium the gap widens with distance (−4.97 to −7.28 nats), which runs against the paper's claim that the J-lens is about future effect — [post](https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk)
- Stress tests:
  - Fitting on 150 sequences did not help.
  - The bias term correlates with token log-frequency (r = 0.656).
  - At a 1% sparsity threshold J-lens "won" 7/11 layers, but only via filler tokens driven by massive-activation dimensions.
  - Tuning skip_first improved early-layer rank about 20x, but J-lens still lost.
  — [post](https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk)
- Caveats: 30 fitting sequences vs about 1,000 in the paper, GPT-2 only, and an inconsistent parameter count in the TL;DR. A commenter (williawa) says the interesting claims concern instruction-tuned models and causal mediation, not next-token rank — [post](https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk)
- A related independent result on GPT-2-medium: the raw Jacobian underperforms the logit lens on next-token faithfulness because dominant channels carry about 10x the gain of the residual path. Shrinkage (J + λI) fixes it, scoring 0.294 vs 0.275 for the logit lens at layer 12 — [willkn, research-engineer analysis, 24 Jul 2026](https://www.lesswrong.com/posts/vHxGD5HKsFuBStirq/anthropic-s-j-lens-a-research-engineer-s-analysis)
- Contrasting result on our model family: J-lens beats the logit lens on Llama-3.1-8B (pass@10 0.414 vs 0.277, gap in layers 15–23), and also on Instruct and OLMo, but it reverses on Qwen3-8B (0.246 vs 0.291) — [alexanderquispe/jlens-open-models](https://github.com/alexanderquispe/jlens-open-models)

### Inferences
- The GPT-2 failure is weak evidence against the J-lens on our models. However, the Qwen3-8B reversal in Quispe's repo and the frequency-bias finding suggest including a logit-lens baseline and a token-frequency control, e.g., comparing ranks against a unigram-frequency baseline. A J-lens "intermediate" detection on Qwen3.5-4B should be checked against both.

### Gaps
- No replication specifically on Qwen3.5-4B J-lens quality vs logit lens was found.

---

## Q4. Neel Nanda, "A review of Anthropic's global workspace paper"

### Takeaway
Nanda (with MATS scholars replicating on Qwen3.6-27B) finds the core claim, that a J-space carries intermediate variables, convincing. He is skeptical of several finer claims: poetry and arithmetic did not replicate on Qwen, the multihop dataset was too easy (answer-swaps dominated), multilingual "English default" may be an artifact, and sampling-based steering is confounded. He specifically warns that fine-tuning can distort internals. VERIFIED.

### Cited Findings
- Author, date and context: Neel Nanda, 6 Jul 2026, written at Anthropic's request. Blank and Bhatia replicated core results on Qwen 3.6 27B — [review](https://lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S)
- Critiques:
  - Concepts need not be single tokens, so the J-lens both misses concepts and produces false positives.
  - In the Qwen replication the multihop set was too easy and swapping the answer dominated.
  - "English default" may come from cosine similarity between translations and token-norm effects.
  - Poetry and arithmetic failed to replicate on Qwen.
  - The J-lens shows variables, not algorithms.
  - Steering can simply break the model.
  — [review](https://lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S)
- On fine-tuning and model organisms: fine-tuning can distort internals, e.g., by making a model always think about its narrow tuned domain, which limits generalization from model-organism results — [review](https://lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S)
- Nanda prefers the Jacobian over tuned-lens-style regression because the latter also reflects downstream processing — [review](https://lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S)
- Comments:
  - Ratnaditya J: on a Qwen2.5-7B silent-hint organism, the lens stayed near chance on controls but did not beat a TF-IDF baseline by the pre-registered margin.
  - James Golden: for some ReLU networks, detached Jacobians exactly capture computation.
  — [review](https://lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S)
- The review does not discuss instructed vs automatic computation (per my fetch) — [review](https://lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S)

### Inferences
- The "answer-swap dominates" finding matters for us. If the answer is already linearly present wherever the intermediate is, an intermediate readout may be a correlate rather than a mediator. Include an answer-swap control alongside intermediate-swaps.
- Nanda's fine-tuning-distortion warning cuts both ways for our fine-tuning extension. Narrow fine-tuning could make intermediates leave the J-space, or it could make the tuned domain permanently salient there. A behavior-matched control fine-tune is needed.

### Gaps
- I read a summary of a 30-minute post. Finer details (e.g., the exact Qwen replication numbers) were not extracted.

---

## Q5. "Towards surfacing model algorithms with meta tokens in the J-space" (Bhatia, Blank, Nanda)

### Takeaway
Some J-lens readouts are "meta-tokens" that indicate the procedure being run, not just variables. Examples are Chinese "what does it mean" tokens on ambiguous text, "gcd" on LCM problems, and 大概率 ("most likely") for hedging. Steering with these tokens' vectors has causal effects beyond random controls. VERIFIED.

### Cited Findings
- Authors and date: agam_bhatia, camilablank and Neel Nanda (MATS), 20 Jul 2026 — [post](https://www.lesswrong.com/posts/6ek6n7yZ5DzfarJHy)
- Method:
  - J-lens on Qwen3.6-27B, fit to the penultimate layer on 25 Pile sequences, skipping the first 4 tokens.
  - Meta-tokens appear in "workspace layers" (about 30–90% depth).
  - Steering is compared against random vectors and scored by an LLM autorater.
  — [post](https://www.lesswrong.com/posts/6ek6n7yZ5DzfarJHy)
- Findings:
  - Negative steering on interpretative tokens reduces pun/context recognition.
  - Swapping GCD 9→3 changed LCM(27,90) from 270 to 810, though the "gcd" vector itself was not causal.
  - Suppressing the hedging token makes the model commit to one answer.
  — [post](https://www.lesswrong.com/posts/6ek6n7yZ5DzfarJHy)
- Limitations: one model, single tokens only, and ablating J-lens vectors had little effect. The post does not address instructed vs automatic computation — [post](https://www.lesswrong.com/posts/6ek6n7yZ5DzfarJHy)

### Inferences
- Meta-tokens such as task-type or "arithmetic" tokens are a second readout channel for our design. Under instruction, the model may show a task-indicator token (the original paper shows "arithmetic" before "nine" in the 3²−2 example), whereas automatic computation may show none. Tracking task-indicator tokens alongside the intermediate itself could separate the two regimes.

### Gaps
- No meta-token results exist for Llama or small Qwen models.

---

## Q6. HF blog "J-Space: Yet Another LLM Mind Reader?" (Louapre)

### Takeaway
This is mostly an explainer and critique with a light replication on Gemma-3-4B using the Neuronpedia lens. Its useful contributions are its summary of the paper's selectivity results (separate routes for automatic processing vs explicit report) and of the quantitative limits: J-space explains about 10% of variance or less, and swaps are only partially successful. VERIFIED (blog), with numbers quoted from the paper by the blog.

### Cited Findings
- David Louapre, 13 Jul 2026. Replication on google/gemma-3-4b-pt with Anthropic's jlens code and Neuronpedia's lens (616 WikiText contexts) — [blog](https://huggingface.co/blog/dlouapre/j-space)
- The Spanish→French swap changes the author answer to Victor Hugo while Spanish continuation is unaffected, which the blog reads as separate routes for automatic processing and explicit report — [blog](https://huggingface.co/blog/dlouapre/j-space)
- Quantitative limits reported:
  - Reconstruction explains at most about 10% of variance beyond a random control.
  - Generic concept vectors have about 6–7% of their variance in J-space, and intermediate-concept probes about 10–15%.
  - France→China swap success is 76/192 at ordinary strength and 101/192 at doubled strength.
  - Occupancy plateaus around 25 vectors.
  — [blog](https://huggingface.co/blog/dlouapre/j-space)
- Critiques: verbalizability bias, the average linear approximation (prompt-specific claims need interventions), partial control, and selectivity that is not absolute — [blog](https://huggingface.co/blog/dlouapre/j-space)

### Inferences
- Since only about 10% of variance is in J-space, "an intermediate leaves the J-space after fine-tuning" must be distinguished from "the intermediate is still linearly decodable (probe) but not J-lens-aligned". Pair the lens with linear probes, as R-lens and Luthra both do.

### Gaps
- The Gemma replication numbers in the blog were not separated from numbers quoted from the paper.

---

## Q7. J-lenses across Olmo 3 training (jeeva2812)

### Takeaway
The HF repo is a "red-team characterization" of the J-lens with Olmo 3 7B artifacts. It also contains emergent-misalignment organisms on Qwen2.5-0.5B and Llama-3.2-1B. It reports that training reduces an exploding-gradient measure and builds a sink direction absent at initialization. These are thin, self-flagged, partly retracted results, not a peer-reviewed training-dynamics study. PARTIALLY VERIFIED: the page was fetched, but its metrics are not defined there.

### Cited Findings
- Contents:
  - Olmo 3 7B `Jall_main.pt` and lenses.
  - Qwen2.5-0.5B and Llama-3.2-1B base models plus EM organisms and a benign control.
  - About 9,900 direction readouts.
  - Code at github.com/jeeva2812/jlens-transformation, with report.html and INDEX.html (47 entries).
  — [HF repo](https://huggingface.co/jeeva2812/olmo3-jlens-checkpoints)
- Claims:
  - Training reduces the exploding-gradient measure at layer 8 from 2102 to 32, while "rotation roughly doubles".
  - The sink direction (dim 507) has 0.51–0.67x the gain of content directions and does not exist at initialization.
  - For reading, eigenvectors beat singular vectors (39.6% vs 20.8% on axis probes). For steering, singular vectors win (75.0% vs 44.4%).
  — [HF repo](https://huggingface.co/jeeva2812/olmo3-jlens-checkpoints)
- Self-corrections: an earlier claim that J amplifies the least-used directions was retracted as a massive-activation artifact. The EM result does not replicate on Llama-3.2-1B and "should not be cited" — [HF repo](https://huggingface.co/jeeva2812/olmo3-jlens-checkpoints)

### Inferences
- The only concrete training-dynamics finding, that J-lens gradient pathology falls with training, suggests J-lenses are checkpoint-specific. For our fine-tuning extension we should refit the lens on the fine-tuned model and also read the fine-tuned model with the base lens, then compare both. Otherwise lens drift is confounded with intermediates "leaving".
- The EM non-replication across architectures is a caution that fine-tuning effects on J-space readouts may be model-specific. This argues for running both Llama and Qwen.

### Gaps
- It is unclear whether intermediate Olmo 3 training checkpoints (rather than init vs final) were lensed. The report.html was not read. I found no proper study of J-space across pretraining checkpoints.

---

## Q8. Transformer Circuits October 2026 update

### Takeaway
The October update contains a single item: the Anthropic Fellows Program J++ lens announcement (Ayonrinde & Lindsey). It has nothing on fine-tuning, training dynamics, or instructed vs automatic computation. VERIFIED.

### Cited Findings
- J++ summary: clustering, learned weighting, LRP and post-hoc filtering, with each layer still a single linear map. It surfaces intermediates more reliably than J-lens or R-lens. The page has no other sections — [TC Oct 2026 update](https://transformer-circuits.pub/2026/october-update/)

### Inferences
- I found no Anthropic follow-up on selectivity or automaticity as of 2026-11-29.

### Gaps
- None beyond the above.

---

## Q9. Neuronpedia J-lens tooling and the oracle lens

### Takeaway
huggingface.co/neuronpedia/jacobian-lens hosts J-lens, J++ and R-lens files for about 40 models, including all three lens types for both Llama-3.1-8B-Instruct and Qwen3.5-4B. I found nothing describing an "oracle lens" reimplementation beyond `oracle/` folders with their own LICENSE and CREDITS files. VERIFIED (except the oracle lens).

### Cited Findings
- Llama-3.1-8B-Instruct: J-lens fitted by Neuronpedia on 461 prompts; J++ (recall@10 52.7%) and R-lens fitted by bubskee — [HF](https://huggingface.co/neuronpedia/jacobian-lens)
- Qwen3.5-4B: J-lens by Neuronpedia (417 prompts) and a second by Mateusz Piotrowski (@mntss, 1,000 prompts); J++ (recall@10 57.2%) and R-lens by bubskee — [HF](https://huggingface.co/neuronpedia/jacobian-lens)
- Fitting and format details:
  - Up to 1,000 WikiText-103 prompts of 128 tokens, stopping when maps stop changing.
  - Files contain fp16 `J` maps, and the readout is `logits = unembed(h @ J[ℓ].T)`.
  - All lenses map to the final block except Qwen3-14B and DeepSeek.
  - J++ files were converted to fp16 with relative error of 2.7e-4 or less.
  — [HF](https://huggingface.co/neuronpedia/jacobian-lens)
- Explorer at neuronpedia.org/jlens — [HF](https://huggingface.co/neuronpedia/jacobian-lens)
- Quispe's repo notes a final-norm correction is needed for Qwen3.5/3.6 lenses — [jlens-open-models](https://github.com/alexanderquispe/jlens-open-models)

### Inferences
- The two Qwen3.5-4B J-lenses differ in prompt count (417 vs 1,000). Using both is a cheap fit-noise robustness check. Recall@10 numbers marked † are self-reported.

### Gaps
- Oracle lens: nothing found describing what it is, who made it, or how it differs. This needs a direct look at the repo tree.

---

## Q10. Other 2026 work, and is our project scooped?

### Takeaway
**Not scooped as a systematic open-model study, but the core hypothesis is already in the original paper.** Gurnee et al. explicitly propose that the J-space "selectively mediates flexible but not automatic cognition" and that "J-space-independence" could operationally define automaticity. They show it on Claude with the Spanish/French passage and line-count experiments, where lens content scales with how much the value must be held for a further operation. No follow-up I found systematically tests instructed vs automatic intermediates on open models, across J/J++/R lenses, or via fine-tuning that pushes intermediates out of J-space. The closest pieces are below. The original-paper claims are VERIFIED from transformer-circuits (first 100k characters). The coverage gap is inferred from search, which is not exhaustive.

### Cited Findings
**The original paper already contains the hypothesis:**
- Section "The J-space selectively mediates flexible but not automatic cognition": "some tasks can proceed independently of the J-space, while others require it". The authors suggest "J-space-independence" as "an operational definition of automaticity in a language model" — [Gurnee et al.](https://transformer-circuits.pub/2026/workspace/index.html)
- Spanish passage, four tasks (continuation, anomaly detection, explicit report, flexible computation): "Spanish" appears in readouts at similar rates in all four conditions across eight passages, but swaps affect only report and flexible tasks — [Gurnee et al.](https://transformer-circuits.pub/2026/workspace/index.html)
- Line-count task: count content in the lens is near zero for automatic line-wrapping, moderate for explicit report, and highest when the count must feed a further operation (first letter of the spelled count). Swapping 40s→60s changes the report but not the wrap decision — [Gurnee et al.](https://transformer-circuits.pub/2026/workspace/index.html)
- Instructed mental arithmetic ("3²−2"; "(4+17)×2+7") shows intermediates surfacing in sequence. Ablating the top-10 lens directions kills multi-hop accuracy but leaves shallow tasks largely intact. CoT GSM8K is more robust than direct answering, read as externalizing workspace content — [Gurnee et al.](https://transformer-circuits.pub/2026/workspace/index.html)
- On fine-tuning: post-training gives the J-space the Assistant's point of view. In misaligned organisms the lens reveals "reward"/"bias" and "secretly"/"trick". "Counterfactual reflection training" puts concepts such as "ethical"/"honest" into the workspace, and ablating them reverts the behavioral gain. All of these move concepts into the J-space, not out of it — [Gurnee et al.](https://transformer-circuits.pub/2026/workspace/index.html)
- One important observation: in the Spanish case the concept is present in readouts in all conditions, but it is causally used only in flexible conditions. Readout presence alone did not separate automatic from instructed there; causal swaps did — [Gurnee et al.](https://transformer-circuits.pub/2026/workspace/index.html)

**Multi-hop causal replications (open models):**
- Mirella Zeisler, 28 Sep 2026, Qwen3.6-27B and Gemma 3 27B-it:
  - Intermediate swaps raise counterfactual probability but flip top-1 only 6–11% of the time (vs 54–70% reported for Claude).
  - Answer swaps beat intermediate swaps in 3/4 conditions.
  - R-lens gets 12/28 flips on Gemma vs 2/28 for J-lens.
  - Lenses were fit on only 25 prompts. Concurrent work by Amaljith Kuttamath (Qwen2.5-3B-Instruct, Gemma-4-E2B-it) reports a similar asymmetry (not fetched).
  — [post](https://www.lesswrong.com/posts/pnDjvdo6cX2H7Ddsy/is-the-j-space-a-global-workspace-for-multi-hop-reasoning-an)
- alexanderquispe/jlens-open-models (around Oct 2026, Llama-3.1-8B as reference model):
  - A country-vector swap changes the capital answer in 59–80% of trials (logit lens at most 14%, random 0%).
  - "Weekday circle": the computation happens at the day token in layers 0–17, where lens directions do nothing, then moves to the last token from layer 18, where the lens reads it. This is relevant to "when intermediates appear".
  - "Notices but does not say" and "false context" experiments: the truth appears in the workspace before a false output.
  — [repo](https://github.com/alexanderquispe/jlens-open-models)

**Fine-tuning / training against J-space:**
- Mohammad Mosafer, arXiv 2610.04316 (3 Oct 2026):
  - Paired base-vs-tuned checkpoints, 135M–1.5B.
  - At 0.5B, DPO installs refusal while J-space recognition of safety content drops to chance. Training can widen the "accessibility gap".
  - Monitor-aware suffixes evade the J-space monitor at no behavioral cost, and a training-time defense fails re-attack.
  This is the closest prior result to "fine-tuning makes content leave the J-space" — [arXiv](https://arxiv.org/abs/2610.04316v1)
- Kartikay Luthra, "J-space auditing might be unreliable", 16 Sep 2026:
  - A Qwen3-8B reward-hacking SFT organism.
  - Decoded J-space overlapped substantially between base and tuned checkpoints, and stayed similar across monitoring conditions even as behavior changed (65%→42.5% exploit).
  - J-space did not help the auditor.
  - Sparse J-space explains about 6–7% of variance.
  — [post](https://www.lesswrong.com/posts/69fachkoAs2ZHeSst/j-space-auditing-might-be-unreliable-1)
- speediedan/interpretune issue #666 proposes "Fine-tuning in J-space" (auxiliary losses on lens readouts). It is a proposal only — [GitHub issue](https://github.com/speediedan/interpretune/issues/666) (UNCERTAIN, snippet only)

**Theory papers:**
- Ostrow, Qian, Liu, Fiete, "A Mathematical Theory of the Jacobian Lens", arXiv 2610.31955 (v1 22 Oct, v2 23 Nov 2026):
  - The J-lens preferentially detects "coherent features" that behave like leading finite-time Lyapunov modes: they amplify perturbations across layers and are consistent across positions and contexts.
  - Validated on a Bayes filter and a toy transformer on HMM data.
  - Introduces ω-J-lenses for different temporal scales.
  — [arXiv](https://arxiv.org/abs/2610.31955)
- Yan et al., "Short Horizons and Sparse Concepts: a Mathematical View of the Readout in the J-lens", arXiv 2608.25347 (26 Aug 2026):
  - The Jacobian is an expectation over anticipated future readouts.
  - Its energy is sparse and decays with depth, splitting into short-horizon (diagonal) and sparse-concept components.
  - A "decoupling" strategy improves intermediate-concept readout.
  — [arXiv](https://arxiv.org/abs/2608.25347)

**Applications:**
- Molinari & Bettineschi, "Multi-Agent Collusion and the J-Space", arXiv 2611.02153 (1 Nov 2026):
  - 86% of colluders represent misrepresentation or concealment before replying.
  - A steganographic hidden count is held in the receiver's J-space and is causally editable.
  - The unsupervised J-PACT detector retains 85% of supervised probes' above-chance AUROC.
  The paper states that the J-space "has been used to detect deception in single LLMs" — [arXiv](https://arxiv.org/abs/2611.02153)
- Kim, Feldt, Yoo, "Foreword", arXiv 2610.28187 (20 Oct 2026): J-lens features predict LLM test failures before generation, with ROC-AUC +0.14 on average over Clotho — [arXiv](https://arxiv.org/abs/2610.28187)
- Wu et al., "J-CoT: Chain-of-Thought in J-Space", arXiv 2607.21981 (24 Jul 2026, work in progress): latent recurrent reasoning that passes vocabulary-indexed "J-thoughts" between cycles — [arXiv](https://arxiv.org/abs/2607.21981)
- "Output-Aware Block Influence: Jacobian-Lens Weighting for Depth Pruning", arXiv 2611.00015 — [arXiv](https://arxiv.org/html/2611.00015) (UNCERTAIN, title only)
- Engineering analysis by willkn (24 Jul 2026):
  - About 100 prompts suffice, and early layers converge more slowly (layer 4 has about 4x the error of layer 20).
  - Cost is driven by the earliest layer used.
  - Shrinkage J+λI is recommended.
  — [post](https://www.lesswrong.com/posts/vHxGD5HKsFuBStirq/anthropic-s-j-lens-a-research-engineer-s-analysis)
- Secondary and low-reliability sources (not used for claims): jspace.com, lilting.ch, alphasignal, Baidu wiki, tylercrosse.com notes, unfinishablemap.org — e.g. [tylercrosse notes](https://www.tylercrosse.com/ideas/2026/circuits-workspace/)

### Inferences
- **Scoop assessment.** The conceptual claim that instructed/flexible computation routes through J-space and automatic computation bypasses it belongs to Gurnee et al. Our project should frame itself as a systematic, open-model, multi-lens test of that claim, not as originating it. Open gaps nobody has filled (per my search):
  - Layer-resolved onset timing of intermediates under instructed vs automatic variants of the same computation.
  - Robustness of that onset to J++ and R-lens, which shift onset earlier by many layers.
  - The original's evidence covers only a few hand-built cases on Claude.
  - Fine-tuning designed to move an intermediate out of the J-space while preserving behavior.
- **Readout vs causality.** In Gurnee's Spanish example, the concept was present under automatic processing but not causally used. Our "intermediate appears in readout" measure may therefore show no instructed/automatic difference even where routing differs. Plan swaps and ablations as the primary test of "routing", and treat readout onset as secondary.
- **Small-model fragility.** Zeisler's 6–11% top-1 flip rates on 27B open models, R-lens's weaker small-model performance, and the Qwen3-8B logit-lens reversal mean effects on 4B/8B models may be small. Use probability-shift metrics, not just top-1 flips, and use adequately fit lenses (Zeisler used only 25 prompts).
- **Fine-tuning extension.**
  - Mosafer's DPO result (recognition to chance while behavior is preserved) and Luthra's (readouts barely change despite behavior change) give contradictory priors on whether fine-tuning moves content in or out of J-space.
  - The Olmo repo suggests J-lens properties change with training. Refit lenses per checkpoint and also use the base lens.
  - Nanda's distortion warning argues for a matched control fine-tune.
- **Theory link.** The Ostrow et al. "coherent features" account (directions that amplify across layers and persist across positions) predicts which intermediates the lens can see. Intermediates computed transiently at one position, as in automatic processing, may be invisible for lens-theoretic reasons rather than routing reasons. This is a key alternative explanation to address.

### Gaps
- I did not read the original paper's Discussion/Limitations or appendices (only the first 100k of 336k characters), nor any appendix on multi-token extensions or layer dependence.
- I did not find or fetch: Amaljith Kuttamath's replication; any X/Twitter threads; Alignment Forum-only posts; and the J-lens deception-detection work that 2611.02153 alludes to (the cited single-LLM deception paper is unidentified).
- Search coverage of arXiv is not exhaustive, and there may be very recent (Nov 2026) preprints that search did not index.
- No source found on "J-lens and chain-of-thought faithfulness" beyond the original's CoT-GSM8K ablation and J-CoT.
