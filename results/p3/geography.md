# P3 geography baseline

**The two-operation design passed the development gate.** These are inference measurements on the original Llama-3.1-8B-Instruct checkpoint. No adapter training ran.

The probe swaps the country directions at the capital cue. The foil belongs to a different country and uses the same operation. Values in the table are the change in the foil-versus-correct logit gap. The country effect subtracts the magnitude-matched random edit. Intervals resample countries and treat the intervention partners as fixed.

| Operation and wording | Correct | Country swap minus random | 95% interval | Answer-direction swap |
|---|---:|---:|---:|---:|
| Official language, training wordings | 18/18 | +6.82 | [4.88, 9.07] | +7.30 |
| First letter, training wordings | 18/18 | +4.68 | [2.53, 6.95] | −0.009 |
| Official language, unseen wording | 9/9 | +6.67 | [4.79, 8.83] | +6.87 |
| First letter, unseen wording | 9/9 | +4.48 | [2.33, 6.81] | −0.008 |

The first-letter task gives stronger evidence of a country-specific effect. For language questions, directly swapping the answer directions moved the answer by roughly as much as swapping the country. Report the results by operation when interpreting what changed after training.

## Literal training prompts at step zero

| Pool | Correct | Country swap minus random | 95% interval |
|---|---:|---:|---:|
| Repeated | 48/48 | +6.73 | [5.28, 8.17] |
| Varied | 79/80 | +6.61 | [5.04, 8.20] |

These pools overlap and were scored with the same untrained model. They measure feasibility and give no estimate of a training effect. The one canonical-target mismatch was `Mandarin Chinese` versus `Chinese`. The single-token target and exact generated-answer rubric were applied unchanged.

## Design changes after the first screen

The initial screen included last-letter questions. Accuracy was 2/18 under the training wordings and 2/9 under the reserved wording. The net swap effect was +0.43 and +0.39 logits, respectively. The final design retains language and first letter and uses a separate matched-exposure block to reserve unseen country–operation combinations. The second screen reuses the nine development countries with the final rules and foil assignment. It validates the revised setup before training. All development countries stay outside training and final evaluation. The practiced and held-operation tests deliberately reuse training countries as specified by their splits.

- [Protocol and commands](../../docs/p3_geography.md)
- [Two-operation development records](geography_two_operation_baseline.json)
- [Two-operation literal training-prompt records](geography_two_operation_training_pool.json)
- [Three-operation screen](geography_three_operation_screen.json) and [original training-prompt measurements](geography_three_operation_training_pool.json)
