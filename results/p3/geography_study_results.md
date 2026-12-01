# P3 geography study results

All 36 runs completed, with 12 paired training seeds across repeated practice, varied practice, and an answer-copy control. Each run evaluated its 176 prespecified prompts at step zero and five trained checkpoints. The primary comparison uses practiced first-letter questions, the original J-lens, and the change from step zero to step 600. It averages the two evaluation wordings, two foils, and layers 5–14. [Frozen study protocol](../../docs/p3_geography_study.md)

## Primary result

The country-swap effect grew **2.69 logits more under repeated practice than under varied practice**. The 95% bootstrap interval over seeds and countries was **[+0.49, +5.53] logits** and the two-sided paired sign-flip test gave **p = 0.0288**. Ten of 12 seed pairs favored a larger effect after repeated practice. This is opposite the prespecified prediction. The two counterbalanced country–operation assignments gave estimates of +0.85 and +4.53 logits, so the magnitude varied by assignment. The estimate exceeded the prespecified 0.50-logit resolution threshold, while the interval extended slightly below it.

Refitting the lens to the trained checkpoints gave **+2.45 logits**, with a 95% seed-and-country interval of **[+0.22, +5.26]**. This shows that the positive contrast persists when the lens is recalibrated to the adapted models. [Primary analysis and all seed estimates](geography_study_primary_analysis.json)

## Robustness and limits

| Comparison | Repeated minus varied (logits) | 95% interval over paired seeds |
| --- | ---: | ---: |
| Practiced first letter, intervention size fixed at baseline | +4.46 | [+1.71, +6.94] |
| Practiced first letter, last capital token only | +1.97 | [+0.69, +3.27] |
| Practiced first letter, last token of the whole prompt | +0.001 | [−0.009, +0.011] |
| First letter, 12 new countries | +2.77 | [+1.25, +4.40] |
| First letter, matched-exposure operation | +1.50 | [+0.32, +2.64] |
| First letter, held operation | +0.86 | [−0.15, +1.93] |
| Practiced language, all capital tokens | +1.12 | [−0.11, +2.45] |

The secondary intervals describe variation across paired seeds on the sampled countries. They are unadjusted for multiple comparisons. The first-letter effect survives matching the intervention size and is concentrated at the capital cue. At the final prompt token, both the measured effect and the applied intervention norm were small. The new-country result extends the observed pattern to the 12 held-out countries in this setup. The held-operation contrast is uncertain. Neither practice arm emitted the practiced answer as the exact answer to the held operation at step 600 (0 of 384 opportunities in each arm).

For practiced first-letter questions, the mean net swap effect rose from 3.51 logits at baseline to 9.35 with repeated practice and 6.66 with varied practice. The paired contrast reached +3.82 logits at step 48 and stayed positive through the endpoint. Clean endpoint accuracy was 100% and 96.6%, respectively. Direct swaps of the first-letter answer directions shifted logits by less than 0.01 in both arms, while direct language-answer swaps were large. The copy control reached only 3.1% clean accuracy on practiced first-letter questions. Its comparison combines intervention changes with loss of task performance.

On held-out WikiText, top-10 fidelity within the 128-token bank averaged 41.9% with the refit and 34.8% with the original lens on the repeated-practice endpoint. The varied-practice endpoint gave 44.3% and 35.6%, respectively. The result supports a change in causal sensitivity to the tested country directions at the capital cue in this model. Claims about the model’s complete internal route or automaticity beyond this task require separate evidence. [Checkpoint-level diagnostics](geography_study_diagnostics.json)

## Exposure and scope

On the primary pairs, repeated practice supplied 200 examples and varied practice supplied 100. The +2.69-logit result therefore estimates the difference between the two training schedules. The positive new-country result, including +2.42 logits after refitting, extends the pattern to questions with zero direct training exposure. It does not separate the effects of repetition and variety. The [factorial follow-up](../../docs/p3_geography_followup.md) varies those factors independently.

The Valletta first-letter prompt illustrates the distinction between scores and predicted answers. Swapping Malta and Serbia at layer 10 in seed 0 moved the chance of `S` from 0.055 to 0.149 per billion after repeated practice and from 3.00 to 3.85 per billion after varied practice. `M` remained the most likely answer. The intervention changes the two tested directions at the cue, and country information can persist elsewhere in the model.
