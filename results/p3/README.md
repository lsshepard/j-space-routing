# P3 questions and results

| Study | Protocol and question sets | Results |
| --- | --- | --- |
| Geography, 36 runs | [Protocol](../../docs/p3_geography_study.md) · [Frozen plan](geography_study_plan.json) · [Literal prompts and training counts](geography_study_prompt_catalog.json) | [Findings and limitations](geography_study_results.md) · [Primary analysis](geography_study_primary_analysis.json) · [Diagnostics](geography_study_diagnostics.json) |
| Factorial follow-up, 24 runs | [Protocol](../../docs/p3_geography_followup.md) · [Frozen plan](geography_followup_plan.json) · [Literal prompts and training counts](geography_followup_prompt_catalog.json) | [Passed pilot](geography_followup_pilot.json). Full run in progress. |
| Development pilots | [Geography](geography.md) · [Arithmetic](arithmetic.md) | [Projected refit benchmark](projected_refit_timing.md) |

## Inspect an individual geography result

[Scored questions and foils](geography_study_questions.json) gives the literal evaluation prompts and answers. Each row in the [compressed evaluation records](geography_study_evaluations.jsonl.gz) identifies a question, condition, seed, checkpoint, and intervention. `concept`, `random`, and `answer` are mean changes in the foil-minus-correct logit gap. The net country-swap effect is `concept - random`.

For practiced first-letter questions at step zero and the endpoint, `foil_layers` contains the original lens's per-layer scores in foil order. Each score is `[correct_logit, foil_logit, correct_logprob, foil_logprob]`. Exponentiate a log-probability to get the recorded next-token probability. The export reproduces the original and refitted primary estimates. [Export code](../../scripts/modal_p3_diagnostics.py)
