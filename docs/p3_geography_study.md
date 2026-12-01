# P3 geography study protocol

[Completed study results](../results/p3/geography_study_results.md) include the primary contrast and endpoint diagnostics.
[Factorial follow-up](p3_geography_followup.md) varies target repetition and auxiliary-operation variety independently.

Does repeated practice on a fixed capital-to-answer mapping reduce the causal contribution of country-associated directions relative to practice on varied operations? Compare the same projected-country swap before and after LoRA training. The prespecified direction is a smaller swap effect with repeated practice. The design measures sensitivity to the specified intervention at the capital and supports an interpretation about routing through those directions. It cannot establish that the model has stopped representing the country elsewhere.

## Data and randomization

- Use the existing pinned Llama 3.1 8B Instruct checkpoint and J-lens. Select 72 countries without looking at the causal results for the planned confirmation prompts. Inclusion requires a single token for the country and for both canonical target answers under the exact prompt boundaries. English capital names follow the project’s inventory and common geographical names. The language operation uses one canonical reference language per country. Some countries have additional correct languages. [UN geographical names database](https://unstats.un.org/unsd/geoinfo/geonames/About.htm)
- Assign 48 countries to training, 12 to development, and 12 to the entirely unseen evaluation split. Compare the repeated and varied conditions on 32 of the training countries. Match exposure on the remaining 16 and reserve their alternate operation for a distinct evaluation split. Use two training wordings and two separate evaluation wordings. The four evaluation splits contain 64 practiced-operation, 32 held-operation, 32 matched-exposure, and 48 new-country prompts.
- For the repeated condition, each country receives one operation. For varied practice, 32 countries receive both operations and the remaining 16 receive the same operation as in the repeated condition. Each 192-example cycle has the same number of training presentations per country, wording, and operation in both conditions. Paired runs use the same country and wording order. The concentration of exposure to the specific practiced country–operation pair is part of the treatment. The copy condition uses answer-only copying, with the answer distribution pooled equally from the other two branches.
- Run 12 paired training seeds across the three conditions for 36 adapters. Reverse the practiced operation for every country on half of the seeds. Each seed then contributes 16 practiced first-letter countries, and all 32 enter the primary test across the two assignments. Train for 600 updates of batch size 16, saving at 12, 48, 120, 300, and 600. Every checkpoint occurs at a completed exposure cycle.

## Outcomes and inference

The primary estimate is the difference between repeated and varied practice in change from step zero to step 600. Use first-letter questions in the practiced split, the original J-lens, and a signed swap effect defined as the change in foil-versus-gold logit margin for the concept edit minus the norm-matched random edit. Average the two unseen wordings, two same-operation foil countries, and layers 5–14. A negative contrast supports the preregistered prediction. The planned resolution threshold is 0.50 logits. Aggregate within seed and country before estimating uncertainty. Report the 12 paired seed estimates, a two-sided paired sign-flip test, and confidence intervals that resample seeds and resample both seeds and countries within assignment. The second interval tests sensitivity to the sampled countries. Twelve seeds improve precision over six. Achievable precision depends on the between-seed and country variation measured in the study.

As a prespecified robustness check, repeat the primary contrast with the projected refit at baseline and endpoint. Fit on the same 100 WikiText passages and score within-bank fidelity on 30 independent passages. Inspect fixed intervention magnitude, cap-end and last-prompt-token positions, direct answer-direction swaps, clean exact accuracy, and the held and new country–operation contrasts. The language condition is secondary because the development screen showed that a direct answer swap also moved language predictions. Treat intermediate checkpoints and diagnostic subgroup results as secondary. Development acceptance required at least 85% exact first-letter accuracy, an average swap effect of at least +1.0 logit, and a positive lower country-bootstrap endpoint for all four wordings. The expanded preflight passed on the 12 development countries.

## Execution

The cloud controller starts all three conditions for one planned seed and checks artifact integrity before releasing the remaining 33. Results, exact split manifests, LoRA checkpoints, and controller progress are written to `jspace-p3-study-results`. The controller and GPU workers run on Modal independently of the launch client.

```sh
modal volume get jspace-p3-study-results /geography-llama31-v1/status.json -
```

[Frozen plan](../results/p3/geography_study_plan.json) · [Development results](../results/p3/geography_study_preflight.json) · [Refit benchmark](../results/p3/projected_refit_timing.md)
