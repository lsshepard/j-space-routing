# P3 arithmetic baseline

Decision: **failed the development gate**. The proposed Llama arithmetic protocol is not ready for a training comparison. No adapter training was launched.

The primary baseline used 48 development prompts from eight operand pairs with sums 48–55, each crossed with six multipliers. The prompt was the reserved wording (`Calculate … Result:`). Swaps affected the four cue tokens at one layer at a time in layers 5–14. Each prompt had two foils with the same multiplier. The comparison used a random edit matched to the realized intermediate-swap magnitude at each position.

| Measure | Planned pilot | Gate |
|---|---:|---:|
| Full generated number correct | 31/48 (64.6%) | ≥85% |
| Intermediate swap shift | +0.0278 logits | — |
| Matched random edit shift | +0.0319 logits | — |
| Answer-direction swap shift | +0.0674 logits | — |
| Intermediate minus random | −0.0041 logits | ≥+1.0 logit |
| Operand-pair bootstrap interval | [−0.0539, +0.0507] | Lower endpoint above zero |

The result concerns this prompt format, layer band, intervention and task set. Arithmetic performance on other inputs and intervention effects at other locations are separate questions.

- [Primary baseline records](arithmetic_baseline.json)
- Llama weights/tokenizer mirror revision `4699cc75b550f9c6f3173fb80f4703b62d946aa5`, Neuronpedia lens repository revision `d2527c3cdbaa60dd4b65cbca1604921f044e989a`, verified against the run's cache. The initial JSON's `model_revision` is null because Transformers did not expose the revision on the model configuration. Both revisions are pinned in subsequent runs.
- Modal A100-40GB, bfloat16 model, PyTorch 2.9.1+cu128, Transformers 5.24.1, `jlens` commit `581d398613e5602a5af361e1c34d3a92ea82ba8e`.

## Exploratory follow-up

After the gate failed, the follow-up used 36 alternate operand pairs within the training sum range (12–47), excluded from both training streams and the planned new-pair evaluation set. It used the simpler P2-style equation template and inspected both the addition cue and the final prompt position. The layer band and scoring method stayed the same. Because the difficulty and wording changed together, this comparison does not attribute the accuracy gain to either factor individually.

| Measure | Addition cue | Final prompt position |
|---|---:|---:|
| Full generated number correct | 31/36 (86.1%) | 31/36 (86.1%) |
| Intermediate swap shift | +0.0061 logits | +0.0030 logits |
| Matched random edit shift | −0.0067 logits | −0.0125 logits |
| Intermediate minus random | +0.0128 logits | +0.0155 logits |
| Operand-pair bootstrap interval | [−0.0201, +0.0465] | [+0.0019, +0.0309] |

This follow-up improves behavioral accuracy but leaves the intervention about two orders of magnitude below the planned one-logit gate at both locations. The positive final-position interval is exploratory and the effect is too small for the proposed experiment.

- [Exploratory records](arithmetic_diagnostic.json)

## Arithmetic activation patching

**The full patch verified that the model responds to transplanted operand information. It did not yield a separate intermediate-sum measurement suitable for the current P3.** The run used inference on the original Llama-3.1-8B-Instruct model. No adapters were trained.

The recipient and donor use different multipliers. The target foil is the donor's sum multiplied by the **recipient's** multiplier. A same-sum donor with different operands controls for transferring activations from a different prompt without changing its sum. A layer and position scan used 36 prompts. Selected sites were evaluated on 36 prompts with disjoint sums, where the original model got 33/36 next-token answers right.

| Patched site (selected on scan set) | Layer | Changed-sum patch minus same-sum patch | 95% operand-pair bootstrap interval |
|---|---:|---:|---:|
| Addition cue, including both operand tokens | 1 | +17.00 logits | [15.35, 18.67] |
| Closing parenthesis, before the multiplier | 19 | −0.024 logits | [−0.057, +0.008] |
| Multiplier token | 29 | +0.036 logits | [−0.067, +0.145] |
| Final prompt token, selected for preferring the transported answer over copying the donor | 8 | +0.141 logits | [+0.014, +0.273] |

The addition-cue result can be explained by substituting the operand representations, then letting the recipient compute normally. It is a positive control for the patching pipeline. The raw JSON's `probe_gate.passed` is true for this cue and describes input or sum information transfer. It does not establish a separable sum representation. The best raw final-token result on the scan set favored the donor's own answer over the transported answer, so it did not qualify as evidence of transferring the sum.

At the successful addition cue, the full changed-sum donor patch shifted the logit gap by +17.92 logits before subtracting the same-sum control. Projecting the donor change onto the two J-lens numeral directions gave +0.00, while applying the complementary component gave +17.95. The ordinary numeral swap gave +0.043. Scaling it to the full donor edit's magnitude raised the shift to +2.29, but it increased the donor's own answer score more than the transported answer score (+2.52 versus +2.29 relative to the clean answer). A magnitude-matched random edit gave +0.10. This points to a limitation of the selected numeral directions and leaves open where or how Llama represents the sum.

Geography remains the task with the qualified intermediate-swap baseline for the current P3 comparison. Arithmetic would need a validated intervention that measures the intermediate separately from the input operands and the downstream answer.

- [Raw confirmation records and all scan summaries](arithmetic_activation_patch.json)
- [Protocol](../../docs/p3_arithmetic.md#inference-only-activation-patching-follow-up)
