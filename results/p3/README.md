# P3 questions and results

| Study | Protocol and question sets | Results |
| --- | --- | --- |
| Geography, 36 runs | [Protocol](../../docs/p3_geography_study.md) · [Frozen plan](geography_study_plan.json) · [Literal prompts and training counts](geography_study_prompt_catalog.json) | [Findings and limitations](geography_study_results.md) · [Primary analysis](geography_study_primary_analysis.json) · [Diagnostics](geography_study_diagnostics.json) |
| Geography study re-scored with scale-free metrics | [Script](../../scripts/p3_scale_reanalysis.py) | [Output](geography_scale_reanalysis.json) |
| Capital dose study, 18 adapters | [Code](../../src/jsr/p3_dose.py) · [Modal](../../scripts/modal_dose.py) · [Analysis](../../scripts/p3_dose_analysis.py) | [Summary](dose_summary.json) · [Raw](raw/dose-llama31-v1.tar.gz) |
| City task pilot and second-letter tuning | [Code](../../src/jsr/city_pilot.py) · [Modal](../../scripts/modal_city_pilot.py) | [Pilot](city_pilot.json) · [Tuning](city_tuning.json) |
| City dose study, 8 adapters | [Code](../../src/jsr/city_dose.py) · [Modal](../../scripts/modal_city_dose.py) · [Analysis](../../scripts/city_dose_analysis.py) | [Summary](city_dose_summary.json) · [Raw](raw/city-dose-llama31-v1.tar.gz) |
| City re-check: trained partners, task-irrelevant readout | [Code](../../src/jsr/city_recheck.py) · [Modal](../../scripts/modal_city_recheck.py) · [Analysis](../../scripts/city_recheck_analysis.py) | [Summary](city_recheck_summary.json) · [Raw](raw/city-recheck-llama31-v1.tar.gz) |
| Core follow-up: transplant swaps, detection at 1% FPR, mediation, probes, J-span-ablated training | [Code](../../src/jsr/city_core.py) · [Modal](../../scripts/modal_core.py) · [Analysis](../../scripts/core_analysis.py) | [Summary](core_summary.json) · [Raw](raw/core-v1.tar.gz) |
| RL (GRPO, KL-anchored) on the city design, 8 seeds | [Code](../../src/jsr/city_core.py) · [Modal](../../scripts/modal_rl.py) · [Analysis](../../scripts/core_analysis.py) | [Summary](core_summary.json) (`city_rl`, `rl_minus_sft`) · [Raw](raw/core-v1.tar.gz) · [Training logs](raw/rl-v1-train-logs.tar.gz) |
| Positive control: J-space country scrambled during training, paired SFT, multi-layer ablation (base, SFT, RL, scrambled), 8 seeds | [Code](../../src/jsr/city_bypass.py) · [Modal](../../scripts/modal_bypass.py) · [Analysis](../../scripts/bypass_analysis.py) | [Summary](bypass_summary.json) · [Raw](raw/bypass-v1.tar.gz) |
| Factorial follow-up, 24 runs | [Protocol](../../docs/p3_geography_followup.md) · [Frozen plan](geography_followup_plan.json) · [Literal prompts and training counts](geography_followup_prompt_catalog.json) | [Passed pilot](geography_followup_pilot.json) · [Primary analysis](factorial/primary_analysis.json) · [Run configs and logs](raw/factorial-runs.tar.gz) |
| Country-signal removal and layer skipping on the 36 + 24 endpoints | [Protocol](reliance_depth/PROTOCOL.md) | [Original](reliance_depth/original-report.md) · [Factorial](reliance_depth/factorial-report.md) · [Raw](raw/reliance-depth.tar.gz) |
| Development pilots | [Geography](geography.md) · [Arithmetic](arithmetic.md) | [Projected refit benchmark](projected_refit_timing.md) |

## Inspect an individual geography result

[Scored questions and foils](geography_study_questions.json) gives the literal evaluation prompts and answers. Each row in the [compressed evaluation records](geography_study_evaluations.jsonl.gz) identifies a question, condition, seed, checkpoint, and intervention. `concept`, `random`, and `answer` are mean changes in the foil-minus-correct logit gap. The net country-swap effect is `concept - random`.

For practiced first-letter questions at step zero and the endpoint, `foil_layers` contains the original lens's per-layer scores in foil order. Each score is `[correct_logit, foil_logit, correct_logprob, foil_logprob]`. Exponentiate a log-probability to get the recorded next-token probability. The export reproduces the original and refitted primary estimates. [Export code](../../scripts/modal_p3_diagnostics.py)
