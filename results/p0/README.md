# Phase 0 results: lens validation

**Run:** 2026-11-30 on one RunPod RTX A6000 (Secure Cloud, $0.69/h). Total spend about $0.30, including two failed setup attempts.
**Code:** `jspace/run_p0.py` and `jspace/core.py`; pod script `scripts/pod_p0.sh`.
**Raw outputs:** `llama3.1-8b-it.json`, `qwen3.5-4b.json`, `pod_log.txt`.

**Task:** capital → country → official language, 28 items (`jspace/p0_data.py`). There are two prompt types, each with a two-example few-shot prefix and no chat template:
- **two-hop:** "The official language of the country whose capital is Lima is" → Spanish. The country is a latent intermediate.
- **one-hop:** "The official language of Peru is" → Spanish. Same answer, no intermediate.

**Models:**
- Llama-3.1-8B-Instruct, loaded from the ungated `unsloth/` mirror; its weights are byte-identical to Meta's.
- Qwen3.5-4B.

Both use the Neuronpedia J-lens, J++ and R-lens.

## A. Sanity checks

| | Llama-3.1-8B-Instruct | Qwen3.5-4B |
|---|---|---|
| Lens source layers | 0–30 (31 layers) for all 3 lenses | 0–30 for all 3 lenses |
| Lens target | final block (layer 31) | final block (layer 31) |
| J-lens fitting prompts | 461 | 417 |
| J++ / R-lens fitting prompts | 64 / 64 | 64 / 64 |
| Unembedding the final block reproduces the model's logits | yes (max abs diff 0.03, bf16) | yes (0.03) |
| BOS token prepended | yes | no (Qwen has none) |

The lenses target the **final** block, not the penultimate layer that the paper uses for Claude.

## B. Behaviour

| | two-hop acc | one-hop acc |
|---|---|---|
| Llama | 1.00 | 0.96 |
| Qwen | 0.96 | 1.00 |

This family is easy for both models without chain-of-thought.

## C. Readout: does the intermediate country appear?

"Hit" means the country's best first-token rank is ≤ 10. The false-positive (FP) rate is the share of the 27 *other* countries' tokens that also rank ≤ 10 on the same prompt. Only correct items are counted.

**Llama-3.1-8B-Instruct**

| Lens | first layer with ≥50% hits, capital token | first layer with ≥50% hits, last token | peak hit rate at last token | max FP rate |
|---|---|---|---|---|
| J-lens | L5 | L14 | 1.00 | 0.05 |
| J++ | L4 | L14 | 1.00 | 0.04 |
| R-lens | L4 | L14 | 0.93 | 0.07 |
| logit lens | L19 | L24 | 0.89 | 0.04 |

**Qwen3.5-4B**

| Lens | first layer with ≥50% hits, capital token | first layer with ≥50% hits, last token | peak hit rate at last token | max FP rate |
|---|---|---|---|---|
| J-lens | L6 | L24 | 0.93 | 0.04 |
| J++ | L4 | L24 | 1.00 | 0.04 |
| R-lens | L6 | L25 | 0.93 | 0.04 |
| logit lens | L0* | L29 | 0.59 | 0.04 |

\*The Qwen logit lens already "reads" the country from the capital token's layer-0 residual. This is probably because neighbouring tokens in the embedding are associated (Qwen ties its input and output embeddings), not because of any computation. It shows why we need the false-positive baseline and a per-layer view.

Takeaways:
- **All three Jacobian lenses read the intermediate, and they agree on where.** At the capital token it appears from about L4–6. At the answer position it appears from L14 in Llama and L24 in Qwen. The false-positive rate stays at or below 7%.
- **The logit lens is much later and weaker.** That matches the J-lens papers and Quispe's open replication.

## D. Swap: is the intermediate used?

At the capital tokens, at a single layer, we exchange the coordinates of country A and country B within the span of their two lens vectors. Success means the top-1 answer becomes B's language. We test 56 pairs per model, sweep all layers, and report the best layer.

| Method | Llama success (best layer) | Qwen success (best layer) |
|---|---|---|
| J-lens vectors | **0.41** (L9) | **0.46** (L9) |
| J++ vectors | **0.50** (L6) | **0.72** (L12) |
| R-lens vectors | 0.05 (L9) | 0.31 (L8) |
| logit-lens vectors | 0.00 | 0.00 |
| random directions (norm-matched) | 0.00 | 0.00 |
| *answer swap* (A's and B's language tokens, J-lens) | 0.29 (L9) | 0.50 (L12) |

Takeaways:
- **J-lens and J++ swaps work** in a band around L5–14 and fail outside it. The logit-lens and random controls fail completely.
- **The answer-swap control is almost as strong.** This replicates Nanda's and Zeisler's caveat: at the capital token the model may already partly represent the *answer* (the language), not only the country. On Qwen the answer swap does as well as the J-lens intermediate swap. Phase 1 must therefore report intermediate-vs-answer swaps, not intermediate swaps alone.
- **R-lens is weak causally on Llama** (0.05) even though its readout looks fine. Readout and causal checks can come apart, which is why we keep the J-lens as the primary lens.
- **Our Llama J-lens swap rate (0.41) is lower than Quispe's 0.59–0.80.** Our protocol differs: one layer, a two-shot prompt, and a strict top-1 criterion. The direction of the effect agrees.

## E. Ablation: projecting out the top 10 J-space directions over a layer band

At each position except the first, we remove the J-lens vectors of the top-10 lens tokens at that position, skipping the clean model's own top-10 next-token predictions. Controls remove 10 random vocabulary tokens' J-lens vectors, or 10 Gaussian directions.

**Llama-3.1-8B-Instruct** (accuracy, two-hop / one-hop)

| Band | none | J-space top-10 | random-token | Gaussian |
|---|---|---|---|---|
| early L3–11 | 1.00 / 0.96 | 0.93 / 1.00 | 1.00 / 0.96 | 1.00 / 0.96 |
| mid L11–20 | 1.00 / 0.96 | **0.71 / 0.96** | 0.96 / 0.96 | 0.96 / 0.96 |
| late L20–29 | 1.00 / 0.96 | **0.43 / 0.79** | 0.96 / 0.96 | 0.96 / 0.96 |

**Qwen3.5-4B**

| Band | none | J-space top-10 | random-token | Gaussian |
|---|---|---|---|---|
| early L3–11 | 0.96 / 1.00 | 0.89 / 0.96 | 0.96 / 0.96 | 0.96 / 0.96 |
| mid L11–20 | 0.96 / 1.00 | **0.57 / 0.75** | 0.96 / 0.96 | 0.96 / 1.00 |
| late L20–29 | 0.96 / 1.00 | **0.07 / 0.18** | 0.96 / 0.96 | 0.96 / 0.96 |

Takeaways:
- **On Llama the mid-band ablation is selective, as the paper predicts.** The two-hop task with its intermediate drops to 0.71 while one-hop recall is untouched (0.96). Matched random controls do nothing.
- **On Qwen the ablation is much less selective.** One-hop also drops, and the late band destroys both. Quispe found the same: on Qwen even the control ablation hurts more.
- **Known bug:** the "fraction of norm removed" statistic is about 0 for Llama. Its denominator includes the very large norm of the BOS / first position. To fix before Phase 1, by computing the statistic over non-sink positions.

## Decisions for Phase 1

1. **Llama-3.1-8B-Instruct is the main model.** Its ablation is selective and the J-lens beats the logit lens clearly. Qwen3.5-4B stays as the replication model, with the expectation that its ablation results will be noisier.
2. **The answer swap is mandatory.** It is nearly as strong as the intermediate swap at the capital token. Swaps must be scored as intermediate vs. answer, and we should also swap at later positions (e.g. the final token), where the two should separate.
3. **Pre-register the swap band (about L5–14 for Llama) and the ablation band (mid, L11–20)** from this run, so Phase 1 doesn't search over layers again.
4. **Treat R-lens as a readout cross-check only,** not a causal one.
5. **Fix the norm-removed statistic.** Add a norm-matched control: random-token vectors scaled to remove the same norm as the top-k ablation.
6. **Use a harder family next.** This one is near ceiling. Phase 1 needs the instructed arms (report, then transform) and families where the "automatic" arm is defined from task structure.
