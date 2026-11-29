# Lens / activation-decoding methods and latent multi-hop reasoning (intermediate-variable representation)

Verification legend: items marked **[V]** were checked against the primary source (abstract or full text) during this research session (2026-11-29). Items marked **[M]** come from prior knowledge of the paper. The URL is the canonical arXiv/primary link, but the specific number or claim was NOT re-fetched this session. The report writer should treat [M] numbers as needing a spot-check before publication.

## (A) Lens methods: what they reveal about intermediates, how they fail, and how readouts are scored

### Takeaway
Vocabulary-projection lenses (logit lens, tuned lens) are cheap and can surface intermediate concepts such as the English pivot and bridge entities in the middle layers. They are unreliable in early layers, model-dependent, and biased toward "what the next token will be," so a single-token readout can miss an intermediate the model actually holds. Patchscopes, SelfIE and trained decoders (LatentQA, Activation Oracles) are more expressive, and Patchscopes does better on early layers. All of them can hallucinate or leak through the prompt. Use at least two methods: a projection lens plus a patching or causal check.

### Cited Findings
**Logit lens**
- The original logit lens (nostalgebraist, 2020) decodes each layer's residual stream with the model's final unembedding. In GPT-2 the guesses converge toward the output gradually, which suggests iterative refinement. — [M] [LessWrong: interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)

**Tuned lens (Belrose et al., 2023)**
- The tuned lens trains one affine "translator" per block of a frozen model, so every hidden state decodes to a vocabulary distribution. It was tested on autoregressive LMs up to 20B parameters and found "more predictive, reliable and unbiased" than the logit lens, which the authors call "often brittle." Causal experiments show the lens uses features similar to the model's own. The latent-prediction trajectory detects malicious inputs "with high accuracy." — [V] [arXiv 2303.08112](https://arxiv.org/abs/2303.08112)
- Specific failure modes: the logit lens performs badly on BLOOM and GPT-Neo (early layers give near-nonsense), and representational drift across layers means the final unembedding is mis-specified for early layers. The paper's main metric is KL divergence or perplexity to the final output distribution. — [M] same paper, [arXiv 2303.08112](https://arxiv.org/abs/2303.08112). The abstract does not state these details; check the full text.
- A methodological consequence: a tuned lens is trained to predict the model's *final* output, so it may suppress intermediate concepts that differ from the final answer. That is exactly the bridge-entity case. This is an inference from the training objective, not a finding stated in a source.

**Future Lens (Pal et al., 2023)**
- Future Lens shows that a single hidden state at position t encodes tokens beyond t+1, using linear approximation and causal intervention. A learned prompt reached about 48% accuracy for predicting the token at t+2 to t+4 in GPT-J-6B. — [M] [arXiv 2311.04897](https://arxiv.org/abs/2311.04897). Relevant here: a lens on the last position may show "planned" later tokens, as in the rhyme-planning results.

**Patchscopes (Ghandeharioun et al., ICML 2024)**
- Patchscopes patches a hidden representation into a separate "target" prompt (for example, a token-identity prompt "cat->cat; 135->135; hello->hello; ?->") and reads the model's own generation. Logit lens, linear shortcuts, tuned lens, Future Lens, the LRE attribute lens, causal tracing and attention knockout are all special cases. — [V] [arXiv 2401.06102 (HTML v4)](https://arxiv.org/html/2401.06102v4)
- **Next-token readout.** From layer 10 upward, the token-identity Patchscope beats the logit and tuned lens on every model tested, with gains up to 98% at layers 18-22. In the first 10 layers *all methods do poorly*; the token-identity prompt is on par with the logit lens, and the tuned lens is slightly better. — [V] [arXiv 2401.06102v4](https://arxiv.org/html/2401.06102v4)
- **Attribute extraction.** A zero-shot Patchscope on GPT-J 6B is significantly better than a logistic-regression probe on 6 of 12 tasks. It wins in early layers, ties in middle layers and is worse in late layers, where representations shift toward next-token prediction. — [V] same
- **Entity resolution.** The subject entity is resolved gradually over roughly the first 5-6 layers. In the Diana example: "Wales", then "Princess of Wales", then the full entity by layer 6. Rare entities score significantly lower. — [V] same
- **Multi-hop correction (Vicuna 13B, n=46).** Patchscope 50%, chain-of-thought 35.71%, vanilla 19.57%. Caveats: this used structural knowledge of how the queries were built, and the sample is small. — [V] same
- **Stated failure modes.** The placeholder "x" can contaminate early layers and multi-token generation. Results are sensitive to the target prompt, and the authors say they do not understand this sensitivity well. Late-layer readouts are weaker. — [V] same

**SelfIE (Chen et al., 2024)**
- SelfIE ("Self-Interpretation of Embeddings") injects a hidden embedding into an "interpretation" prompt and lets the model describe it in open-ended text. It was used on LLaMA-2 to read out reasoning about ethical decisions, prompt injection and harmful knowledge, and to support "supervised control" edits. — [M] [arXiv 2403.10949](https://arxiv.org/abs/2403.10949)

**LatentQA / Activation Oracles (2024-2026)**
- LatentQA (Pan et al., 2024) frames activation reading as open-ended QA, using a decoder LLM fine-tuned with "Latent Interpretation Tuning" on supervised data. — [V via search snippet] [arXiv 2412.08686](https://arxiv.org/abs/2412.08686)
- Activation Oracles (Karvonen et al., ICML 2026) train LLMs to answer arbitrary natural-language questions about activations and test them out of distribution. They can recover fine-tuned information that is not in the input text (biographical knowledge, malign propensities). The best AOs match or beat white-box baselines on all 4 tasks, and beat the best overall baseline on 3 of 4. Training on more diverse data (classification plus self-supervised context prediction) helps. — [V abstract/snippets] [arXiv 2512.15674](https://arxiv.org/abs/2512.15674); [PMLR v306](https://proceedings.mlr.press/v306/karvonen26a.html)
- "Building Better Activation Oracles" (2026) reports that current AOs suffer from **hallucination and vagueness** and proposes a better conversational training dataset. — [V snippet only] [arXiv 2606.02609](https://arxiv.org/pdf/2606.02609)
- Key risk for an intermediate-variable study: a trained decoder can "answer" from its own world knowledge, for example infer "Austin" from a "Dallas" representation, rather than from the presence of a Texas representation. This is the false-positive problem. Controls should include shuffled or other-position activations and cases where the decoder's prior would give a different answer. This is an inference; no source quantifies the problem for multi-hop bridge entities.

**Attention lens**
- Attention Lens (Sakarvadia et al., 2023) trains per-attention-head lenses that map head outputs to vocabulary, to see what each head contributes. — [M] [arXiv 2310.16270](https://arxiv.org/abs/2310.16270)
- The same group's "Memory Injections" (2023) found multi-hop failures in GPT-2 and patched them by injecting the "memory" of the bridge entity into specific attention heads, raising the probability of the correct next token. — [M] [arXiv 2309.05605](https://arxiv.org/abs/2309.05605)

**"Do Llamas work in English?" (Wendler et al., ACL 2024)**
- The logit lens on Llama-2 during non-English-to-non-English translation, for example French to Chinese, shows three phases. Early layers decode no clear language. Middle layers decode the *English* version of the answer. Late layers decode the target-language token. The authors argue this reflects an English-biased "concept space" rather than literal translation into English. They use single-token target words and score with probability mass on language-specific token sets. — [V summary] [arXiv 2402.10588](https://arxiv.org/abs/2402.10588)
- Later work challenges the "thinking in English" reading. Harrasse et al. (Nov 2025) use cross-layer transcoders and find a shared, language-agnostic pivot in middle layers that emerges even without English or any dominant training language. They call the logit lens "less fine-grained." — [V snippet] [arXiv 2511.10840](https://arxiv.org/html/2511.10840v2)
- "Leaving the English Basin" (MRL 2026) uses a null-calibrated sentence-level logit lens on 8 models. It argues the informative signal is how sharply a language *exits* the English basin late in the network, not how strongly English appears in the middle. — [V snippet] [ACL Anthology 2026.mrl-1.7](https://aclanthology.org/2026.mrl-1.7.pdf)
- Anthropic's biology paper finds shared, language-independent features for operation and operand, plus language-specific output features. Middle layers are the most language-agnostic, and English is the mechanistic "default." — [V] [transformer-circuits.pub biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)

**Tokenization and detokenization effects on readouts**
- Multi-token words are assembled into an internal "word" representation in early layers ("detokenization"). Before that happens, a lens on the last subword shows only fragments. — [M] Kaplan et al., "From Tokens to Words" [arXiv 2410.05864](https://arxiv.org/abs/2410.05864); Feucht et al., "Token Erasure" [arXiv 2406.20086](https://arxiv.org/abs/2406.20086)
- A logit-lens or tuned-lens readout can only score the *first token* of a multi-token intermediate. Wendler et al. restrict to single-token words for this reason. Rare or multi-token bridge entities such as "Kyrgyzstan" or birth years are therefore systematically under-detected. — [M] consistent with [arXiv 2402.10588](https://arxiv.org/abs/2402.10588)

**How readouts are scored across the literature**
- Probability, or rank of the target token under the lens: logit and tuned lens, Wendler. — [M] [arXiv 2402.10588](https://arxiv.org/abs/2402.10588)
- KL divergence to the final distribution (tuned lens fidelity). — [M] [arXiv 2303.08112](https://arxiv.org/abs/2303.08112)
- Precision@1 for next-token match, and RougeL against reference descriptions (Patchscopes). — [V] [arXiv 2401.06102v4](https://arxiv.org/html/2401.06102v4)
- ENTREC, an entity-recall score computed through the logit lens on the bridge entity's first token, and CNSTSCORE, a consistency score (Yang et al.). — [M] [arXiv 2402.16837](https://arxiv.org/abs/2402.16837)

### Inferences
- For matched pairs in an ~8B model, report the lens readout per layer as both target rank (or reciprocal rank) and probability. Restrict intermediates to single-token words where possible. Avoid drawing conclusions from roughly the first quarter of layers, where every lens is weak.
- The tuned lens is trained to predict the final output, so in multi-hop settings it is biased *against* showing intermediates that are not the answer. The raw logit lens, or a Patchscope token-identity readout, is probably fairer for bridge entities in middle layers. Using both and reporting where they disagree is a cheap robustness check.
- Pair every decoding claim with a causal test, such as patching or swapping the intermediate as in Dallas/Texas to California/Sacramento. The decoders (Patchscopes, SelfIE, AOs) are known to confabulate.

### Gaps
- I found no head-to-head benchmark of logit lens vs tuned lens vs Patchscopes vs AOs *specifically for bridge-entity detection* with false-positive rates.
- I could not verify exact Future Lens or SelfIE numbers this session.

## (B) Latent multi-hop reasoning: evidence, shortcuts, and failure modes

### Takeaway
Latent two-hop composition is real but patchy. It works best when the bridge entity is a high-frequency, single-token-like entity such as a country, US state or language. It fails for bridges like years and for facts learned separately in fine-tuning (the "two-hop curse"). It often co-exists with direct shortcut paths. Failures are commonly explained by "hopping too late": the bridge is resolved too deep in the network for the remaining layers to do the second lookup.

### Cited Findings
**Yang et al. 2024, "Do LLMs latently perform multi-hop reasoning?" (ACL 2024)**
- The paper uses prompts like "The mother of the singer of 'Superstition' is", with Stevie Wonder as the bridge. It tests whether rephrasing the prompt to mention the bridge entity indirectly increases internal recall of it (first hop), and whether that increased recall improves use of its attribute (second hop). Evidence is substantial for the first hop and moderate for the second hop and for full traversal. For some relation types the pathway is used in more than 80% of prompts. Scaling clearly improves the first hop, with no clear trend for the second. — [V] [arXiv 2402.16837](https://arxiv.org/abs/2402.16837)
- Details: TwoHopFact dataset, about 45K prompts across 52 fact-composition types; LLaMA-2 7B/13B/70B; ENTREC as the recall metric. — [M] same

**Yang et al. (Findings of ACL 2025), "...without exploiting shortcuts?" (SOCRATES)**
- SOCRATES removes queries where the head and answer entities may co-occur in training data, or where guessing is possible. With a *country* as the bridge, the best models reach **80% latent composability**. With a *year* as the bridge, this drops to **5%**. A significant gap to CoT remains. — [V] [arXiv 2411.16679](https://arxiv.org/abs/2411.16679)

**Biran et al. 2024, "Hopping Too Late"**
- The bridge entity is resolved in *early* layers and the second hop in *later* layers. When the first hop finishes too late, the later layers may lack the knowledge needed for the second hop. "Back-patching" a later-layer hidden state into an earlier layer fixes **up to 66% of previously incorrect** two-hop queries. — [V] [arXiv 2406.12775](https://arxiv.org/abs/2406.12775)
- They ran on LLaMA-2 7B/13B and LLaMA-3 8B, among others. — [M] same paper; the abstract does not name the models.

**Balesni et al., "Lessons from Studying Two-Hop Latent Reasoning" (earlier titled "The Two-Hop Curse")**
- The authors fine-tuned Llama 3 8B Instruct, Qwen 2.5 7B Instruct, GPT-4o-mini and GPT-4o on synthetic facts: 693 entity triplets, 68,580 QA pairs and 30 paraphrases each. — [V] [arXiv 2411.16353 v4](https://arxiv.org/html/2411.16353v4)
  - One-hop accuracy is near perfect, and CoT two-hop accuracy is high. **No-CoT two-hop accuracy is at chance (0%)** when the two facts were learned separately.
  - Two interventions did not rescue it: forcing layer ordering (first-hop facts in layers 0-12, second-hop facts in 12-24), and logit/embed-lens activation supervision at block 10.
  - It *does* work, above zero, when both facts appear in the same document or in context.
  - With one synthetic and one natural fact (Llama 3 8B), first hop is above 99%, natural second hop about 65%, and **no-CoT two-hop about 20%**.
  - The authors attribute the failure to a representational bottleneck: the bridge must serve as both an output and an input.
  - They caution that no-CoT success on natural-natural pairs may reflect memorization.
- The version 1 title "The Two-Hop Curse" with its stronger "complete failure" framing was softened in later versions. — [M] (the title change is confirmed by the current page title at [arXiv 2411.16353](https://arxiv.org/abs/2411.16353))

**Follow-ups, 2025-2026**
- **Back Attention (Feb 2025).** On prompts like the Mozart example, failures often stem from the relation-attribute extraction stage, where conflicting logits reduce accuracy. Adding back attention, which lets lower layers attend to higher-layer hidden states, improves accuracy across datasets and models. — [V snippet] [arXiv 2502.10835](https://arxiv.org/html/2502.10835)
- **"Why Knowing Both Hops Is Not Enough" (EMNLP 2026 Findings).** Using transformers trained from scratch, the authors find generalization depends on the second hop being in distribution. In failures, lower layers build the right intermediate representation, but upper layers trained on atomic facts only map it to outputs: a "layer-wise mismatch." Recurrent-style training helps. — [V] [arXiv 2608.07261](https://arxiv.org/abs/2608.07261)
- **Guo & Zhu (2025)** reverse-engineer *in-context* two-hop reasoning in a 3-layer transformer. — [V snippet] [arXiv 2502.13913](https://arxiv.org/abs/2502.13913)
- **Shalev et al. (2024), "Distributional reasoning."** Middle layers hold a distribution over possible *intermediate answers*, which is propagated in parallel to final answers on two-hop questions. — [M] [arXiv 2406.13858](https://arxiv.org/abs/2406.13858)

**Press et al. 2022, compositionality gap**
- Models often answer both sub-questions correctly but fail the composed question. The "compositionality gap" stays at roughly 40% and does not shrink with GPT-3 scale. Self-ask and CoT narrow it. — [M] [arXiv 2210.03350](https://arxiv.org/abs/2210.03350)

**Anthropic, "On the Biology of a Large Language Model" (Lindsey et al., 2025; Claude 3.5 Haiku)**
- **Dallas to Texas to Austin.** Dallas features activate Texas features, and "capital" features activate "say a capital." Both feed "say Austin." A *direct shortcut edge* from Dallas to "say Austin" runs in parallel. Swapping Texas features for California (taken from an Oakland prompt) yields "Sacramento"; similar swaps gave Atlanta, Victoria, Beijing and Constantinople. Non-US-state swaps sometimes needed stronger injection. — [V] [biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- **Poetry planning.** Candidate rhyme words ("rabbit", "habit") are active on the *newline token before the line* and shape the line. Injecting "rabbit" or "green" made the line end with the injected word in 70% of 25 poems. Planning features appeared in about half the poems. — [V] same
- **Addition (36+59).** Two parallel pathways run: a rough-magnitude path (about 92) and a ones-digit lookup ("ends in 5"). The model's verbal explanation (carry the one) does not match this mechanism. For "(4+5)*3" an intermediate "9" is computed and actively kept from being output. — [V] same
- **Multilingual antonyms.** Shared operation features (antonym) and operand features (small) combine with language-output features. Swapping antonym for synonym features, or "small" for "hot", changes the output predictably. — [V] same
- **Limitations stated.** Attribution graphs gave satisfying insight for about a quarter of prompts. Attention patterns are frozen, so attention-mediated mechanisms are invisible. Some interventions needed unnaturally large strengths. The case studies are existence proofs. — [V] same
- The methods companion paper covers cross-layer transcoders and attribution graphs. — [M] [transformer-circuits.pub methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

**Arithmetic**
- Nikankin et al. (ICLR 2025) studied Llama3-8B and others. A sparse circuit of mid-to-late-layer MLP neurons, each implementing a simple heuristic such as an operand range or a digit pattern, explains arithmetic with 96% faithfulness. They call this "a bag of heuristics," neither an algorithm nor memorization. — [V snippet] [arXiv 2410.21272](https://arxiv.org/abs/2410.21272)
- A 2025 follow-up argues some heuristic neurons are single-neuron approximations of digit-wise (modular) subroutines. — [V snippet] [arXiv 2508.02513](https://arxiv.org/pdf/2508.02513)

**World-model variables**
- Gurnee & Tegmark (2023) find linear probes on Llama-2 recover lat/long of places and dates of events and people. The representations are mostly linear and robust to prompt variation, with "space and time neurons." — [M] [arXiv 2310.02207](https://arxiv.org/abs/2310.02207)

**Spelling and character-level tasks (relevant to "spell it backwards")**
- CUTE (EMNLP 2024) has 14 task types: spelling, inverse spelling, contains-char, insert/delete/swap/substitute char, and word-level analogues. Most popular LLMs "seem to know the spelling of their tokens, yet fail to use this information effectively to manipulate text." — [V] [arXiv 2409.15452](https://arxiv.org/html/2409.15452v2); [ACL 2024.emnlp-main.177](https://aclanthology.org/2024.emnlp-main.177)
- EXECUTE (2025) is a multilingual extension. Non-English results differ, and models struggle with sub-character components. — [V snippet] [arXiv 2505.17784](https://arxiv.org/html/2505.17784v1)
- Kaushal & Mahowald (2022) find token embeddings linearly encode character membership to a substantial degree. — [M] [arXiv 2206.02608](https://arxiv.org/abs/2206.02608)

**Reversal**
- Berglund et al. (2023), the reversal curse: models trained on "A is B" fail on "B is A" (near 0% for fictitious facts). This matters when a task pair uses the inverse of a relation, such as capital to country vs country to capital. — [M] [arXiv 2309.12288](https://arxiv.org/abs/2309.12288)

**Binding and entity tracking**
- Feng & Steinhardt (2023), binding IDs: in-context entity-attribute bindings are carried by abstract binding-ID vectors that can be swapped and that generalize across tasks. — [M] [arXiv 2310.17191](https://arxiv.org/abs/2310.17191)
- Prakash et al. (ICLR 2024): fine-tuning (Goat, Vicuna) on LLaMA-7B enhances an entity-tracking circuit that already exists in the base model rather than creating a new one. — [M] [arXiv 2402.14811](https://arxiv.org/abs/2402.14811)

**Function and task vectors (relevant to the "instructed transformation" arm)**
- Todd et al. (ICLR 2024), function vectors: a small set of middle-layer attention heads carries a compact representation of an ICL task (antonym, capital, translation, and so on). Adding it to the residual stream in zero-shot contexts triggers the task, and function vectors compose partially. — [M] [arXiv 2310.15213](https://arxiv.org/abs/2310.15213)
- Hendel et al. (2023), in-context learning creates task vectors: ICL compresses demonstrations into one task vector at an intermediate layer, which then modulates the query. — [M] [arXiv 2310.15916](https://arxiv.org/abs/2310.15916)
- Merullo et al. (2023): for relational tasks such as country to capital, models implement word2vec-like vector arithmetic in mid-to-late feed-forward layers. — [M] [arXiv 2305.16130](https://arxiv.org/abs/2305.16130)
- Hernandez et al. (2023): many relations such as country-capital are well approximated by a linear relational embedding (LRE), though some, such as company-CEO, are not. — [M] [arXiv 2308.09124](https://arxiv.org/abs/2308.09124)
- Geva et al. (2023), "Dissecting recall": subject enrichment in early-to-middle MLPs, relation propagation to the last token, then attention heads extract the attribute. — [M] [arXiv 2304.14767](https://arxiv.org/abs/2304.14767)

### Inferences
**Candidate task families for an automatic vs. instructed contrast in an ~8B model**

The "automatic" arm is a single prompt where the intermediate is implied. The "instructed" arm states the transformation explicitly.

1. **City to state/country to capital** (Dallas to Texas to Austin; "capital of the country where X is located").
   - Strongest prior evidence: Anthropic's swap experiments, SOCRATES at 80% for country bridges, Yang et al. at more than 80% pathway use for some relation types.
   - The bridge is single-token and high-frequency, so it is lens-friendly.
   - Risk: a direct shortcut edge co-exists with the multi-hop path.
2. **Country to capital to string operation** (first letter, spelled backwards, letter count).
   - This is the proposed instructed-transformation family.
   - Prior evidence is mixed. Capitals are reliably recalled. CUTE shows character manipulation is the weak step even when spelling is known, so expect low end-task accuracy in an ~8B model for "spell backwards," and better accuracy for "first letter."
   - The intermediate (the capital) should be decodable mid-network. The second step is not lookup-like, so it may fail for the "hopping too late" or layer-mismatch reasons.
3. **Translation pivot** ("the French word for the English antonym of X", or French-to-Chinese translation).
   - Wendler-style English pivot evidence in Llama-2, and Anthropic's operation and operand features.
   - Good for logit-lens readouts if restricted to single-token words.
4. **Antonym-of-X, or other single relation plus language output.**
   - Function vectors exist for these, which makes them an ideal "instructed" control: you can compare a task vector to the latent intermediate.
5. **Rhyme planning** (couplet completion).
   - The intermediate is the planned end word, readable at the newline token.
   - Evidence comes from Claude 3.5 Haiku only, appearing in about half the poems. Replication at 8B is unverified.
6. **Two-step arithmetic** ("(a+b)*c").
   - Anthropic sees the intermediate value. Nikankin's heuristic neurons suggest accuracy and intermediate decodability fall off with operand size.
   - Number tokenization (Llama-3 tokenizes 1-3 digits as one token) helps lens readouts.
7. **Attribute of spouse/parent** (birth year of the spouse of X).
   - Expect poor performance. SOCRATES reports a 5% year bridge, and Balesni found natural-fact no-CoT two-hop is only about 20% even with one natural fact. Useful as a negative control where the intermediate (the spouse) may be decodable but not used.

**Expected 7-9B success rates (rough)**
- Llama 3 8B, two-hop no-CoT with one synthetic and one natural fact: about 20% ([V] Balesni).
- Two-hop with both facts separately fine-tuned: about 0%.
- Shortcut-free country bridges: up to 80% for the best models. These are probably larger than 8B; model sizes were not checked.
- Year bridges: about 5%.
- With CoT, or with the intermediate stated in context (as in the "instructed" arm), accuracy rises substantially in every study.
- So the instructed arm will likely *outperform* the automatic arm. Matching pairs on accuracy, or conditioning analyses on correct trials, is advisable.

**Shortcut controls**
- Filter items where subject and answer co-occur, following SOCRATES.
- Include items with a fictitious first hop provided in context.
- Run swap or patch tests on the intermediate, following Anthropic's Texas-to-California swap. If swapping the intermediate does not change the output, the model is using a shortcut.

### Gaps
- I found no paper that directly contrasts an *automatically used* intermediate with the *same intermediate under an instructed transformation* (such as "take the capital and spell it backwards") using lenses. This appears to be a genuine gap.
- I found no per-model accuracy for 8B models on "capital spelled backwards"-style composite tasks. CUTE per-model tables were not retrieved.
- Rhyme-planning replication in open 7-9B models (Llama/Gemma) was not verified this session.
- Exact Yang et al. 2024 per-hop percentages and model-size breakdowns, and the SOCRATES model list behind the 80% figure, were not retrieved.
