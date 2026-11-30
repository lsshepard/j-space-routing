# J-space routing: research plan

The full literature review is in `reports/J space routing literature review.md`.
The lens inventory and fitting costs are in `docs/p0_1_lens_inventory.md`.

## Summary

We run the study on **Llama-3.1-8B-Instruct**, with its pre-fitted J-lens as the primary lens, and replicate on **Qwen3.5-4B**.

1. **Validate the lens on our prompts** before anything else. Confirm the target layer. Compare against a plain logit lens. Measure the false-positive rate on unrelated prompts.
2. **Pre-register a 2-family pilot.** Each family has three arms, defined from task structure: automatic use, report, and report then transform. The prediction is that J-space involvement rises from the first arm to the third.
3. **Make the causal swap test the main measure.** The paper shows a concept can appear in the readout without being used, so the readout is secondary.
4. **Controls:**
   - an answer-swap control;
   - ablation of random directions with matched norm, number and layer band;
   - logit difference as the metric.
5. **Robustness:** check any absent-concept or layer-onset finding against J++ and R-lens. Analyse with mixed-effects models on 50–100 items per family.
6. **If the pilot shows a difference,** scale to 8–10 families. Then run the practice extension: fixed vs. resampled fine-tuning items, with the lens refit at each checkpoint.
7. **The lie-hiding extension is optional.** Run it only if the J-lens detects lies in the base model.

**Framing:** this is the first systematic, open-model test of the routing criterion that the J-lens paper itself states but leaves untested.

## Why these models

The main model is **Llama-3.1-8B-Instruct**:
- It has J, J++ and R lenses pre-fitted on `neuronpedia/jacobian-lens`.
- The J-lens beats the logit lens on it (pass@10 0.41 vs 0.28 in an open replication). The lens lost on Qwen3-8B.
- An open replication of country swaps on this model gives us a baseline: 59–80% of swaps change the answer.
- It is a standard transformer that tooling already supports.
- It tokenizes multi-digit numbers as single tokens, which the number and arithmetic families need.

The replication model is **Qwen3.5-4B**:
- It has J, J++ and R lenses, plus two independent J-lens fits, which give a free estimate of fit noise.

**Caveats:**
- Llama is older and weaker at instructed transformations.
- Its J++ and R-lens scores are self-reported by a community contributor.

**Decision rule:** before committing, run a 20–30-item behavioural check per pilot family on both models. Choose the main model by which one actually does the tasks.

## Phases

### P0: Setup and lens validation (about $5)

- **Load the lenses.** Check `source_layers` and the target layer. The paper uses the penultimate layer; the code defaults to the final one.
- **Qwen-specific settings.** Apply the final-norm correction for Qwen3.5 lenses and disable Qwen thinking mode.
- **Reproduce a known swap.** Use a country swap and compare against the open Llama replication.
- **Readout metrics.** Score each target by its best rank across its tokenization variants. Also run a logit-lens baseline and a token-frequency baseline.
- **False-positive calibration.** Measure the readout on control prompts and with shuffled targets.
- **Build the causal tools.** The repo has no swap or ablation utilities, so we build them ourselves:
  - J-lens vectors are rows of `W_U J_l`;
  - the swap is a two-vector pseudoinverse swap;
  - the ablation projects out the top-k J-directions across a layer band, sparing the clean top-10 tokens.

### P1: Pilot with 2 families ($12–24)

- **Arms.** Each family has three arms that share the intermediate:
  - automatic use;
  - report the intermediate;
  - report then transform it, e.g. the first letter of the capital or the capital spelled backwards.
- **Defining "automatic".** Define it from task structure, never as "doesn't use the J-space", which would be circular. Latent two-hop questions do **not** count as automatic; the paper treats them as J-space dependent.
- **Behavioural filtering.** Analyse all items first, then correct-only items, and report both.
- **Measures:**
  - the primary measure is the intermediate-swap effect (logit difference);
  - also measure the answer-swap effect, the J-coordinate clamp, and band ablation vs. matched random directions (20–100 draws);
  - readout rank is a secondary measure.
- **Pre-registration.** Commit predictions to this repo before running.
- **Go/no-go.** If the arms differ, scale up. If they don't, check measurement validity before concluding anything.

### P2: Main study, 8–10 families ($36–71)

Candidate families, ranked by expected difficulty at 4–8B. The review has details.

| Difficulty | Family |
|---|---|
| Easy | passage language |
| Easy | code language |
| Easy | tense |
| Easy | sentiment |
| Medium | country → capital → first letter |
| Hard | capital spelled backwards |
| Llama only | arithmetic |
| Expected null | rhyme |
| Negative control | year bridge |

- **Items.** 50–100 per arm per family.
- **Analysis.** Mixed-effects models with family and template random effects, a two-level bootstrap, and a per-family forest plot that includes failed predictions.
- **Lens agreement.** Claim a layer onset only when the J-lens, J++ and R-lens agree.

### P3: Practice → automaticity ($36–60)

- **Which task.** Take the pilot family with the strongest J-space dependence.
- **Training.** LoRA fine-tune under two conditions: a fixed set of compositions and resampled compositions. These mirror consistent vs. varied mapping in Schneider & Shiffrin.
- **Tracking.** At each checkpoint, track accuracy, readout, swap effect and ablation sensitivity. Test on both trained and novel compositions.
- **Lenses.** Refit the J-lens at each checkpoint and also read with the base lens. Check that the lens is still valid on unrelated control tasks.
- **Interpretations to tell apart:**
  - the intermediate is gone;
  - it is present but unused;
  - the lens has broken;
  - the information moved outside the J-space (a linear probe still decodes it).
- **Matched control.** Fine-tune on an unrelated task to rule out generic effects of fine-tuning.

### P4: Hiding deception from the lens (optional, $60–120)

- **Gate.** Proceed only if the J-lens detects lies in the base model, using MASK-style lies-under-pressure prompts.
- **Training.** Penalise the J-lens readout of deception-related tokens, using a candidate token set rather than the full vocabulary.
- **Held-out monitors.** Train them after training, on the frozen model, with thresholds fixed at 1% FPR on clean data:
  - single- and multi-layer linear probes;
  - an attention probe;
  - J++ and R-lens;
  - a refit J-lens.
- **Text vs. activations.** Score monitors on fixed text as well as on the model's own generations, to separate changed wording from changed activations.
- **Capability cost.** Measure it on workspace-dependent tasks (multi-hop, translation) and on automatic tasks (MMLU).

## Budget (RunPod)

| Phase | A100-80GB hours | Community Cloud | Secure Cloud |
|---|---|---|---|
| P0 | ~3 | ~$5 | ~$7 |
| P1 | 10–20 | $12–24 | $21–42 |
| P2 | 30–60 | $36–71 | $63–125 |
| P3 | 30–50 | $36–60 | $63–105 |
| P4 | 50–100 | $60–119 | $105–209 |

Budget about 1.5× this for idle and debugging time. If time runs short, cut P4 before P3.
