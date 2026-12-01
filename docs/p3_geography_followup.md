# P3 factorial geography follow-up

The primary P3 comparison changed both the amount of rehearsal on a specific capital-to-answer mapping and the number of operations associated with a capital. This study varies them independently. The target operation is the first letter of the country whose capital is shown.

## Design

Each of 32 training capitals receives 400 presentations per adapter. Twelve separate development capitals are reserved for the pilot, and 12 further capitals are held out of training. Use the same pinned Llama 3.1 8B Instruct model and original J-lens as P3. The continent prompts use the UN's broad geographic regions, with Americas covering North and South America. Training uses single-token region labels and excludes convention-sensitive assignments. [UN geographic regions](https://unstats.un.org/unsd/methodology/m49/overview/)

| Rehearsal dose | First-letter examples | Auxiliary geography examples | Supplied-code filler |
| --- | ---: | ---: | ---: |
| 100 | 100 | 100 | 200 |
| 200 | 200 | 100 | 100 |

The low-variety adapter receives all 100 auxiliary examples for a capital in one operation, either language or continent. The high-variety adapter receives 50 language and 50 continent examples. Half the capitals are at each dose within each adapter, with equal total auxiliary operation counts in each dose. The filler gives a supplied code to copy in the presence of the same capital. Each capital receives every dose and low-variety operation assignment across the four counterbalancing schedules. Auxiliary answer-token counts balance across the complete design. At each seed, both variety adapters share the same capital and wording order and identical first-letter and filler examples.

The study uses 12 paired seeds and 24 adapters. Each adapter trains at batch size 16 for 800 updates, with checkpoints at 32, 64, 160, 384, and 800. Every checkpoint follows a complete balanced cycle. The evaluation uses 176 prompts per checkpoint across the first-letter target, auxiliary operations, and entirely new countries, all in two unseen wordings.

## Pilot gates

Before launching the study, verify that the literal prompt and answer IDs align with the trainer. Gate on base continent accuracy of at least 85% in each wording, with pooled continent swap minus random of at least +1.0 logit and a positive lower country-bootstrap endpoint. Require at least 95% exact accuracy in each supplied-code wording at baseline and after two disposable 48-step mixed-training trials. In both short trials require at least 85% exact first-letter accuracy for each dose assignment, with a drop of at most ten percentage points from its own baseline. All measured pilot prompts use only the 12 development capitals.

The pilot passed on H100s. Base continent accuracy was 48/48, and the continent swap minus random was +3.95 logits with a country-bootstrap 95% interval of [+2.68, +5.26]. Supplied-code accuracy was 96/96 at baseline and in each short trial. First-letter accuracy was 24/24 before training and after each short trial.

## Analysis

On practiced first-letter questions, measure the original J-lens's country swap minus the magnitude-matched random edit, relative to step zero, at step 800. The prespecified contrasts are high minus low repetition, high minus low variety, and the difference in the repetition effect between variety levels. Report seed- and country-resampled intervals, with familywise intervals for the three primary contrasts. Refit the lens on 100 WikiText passages at the shared baseline and each endpoint, and score it on 30 separate passages. Repeat the contrasts with refitted directions and with the intervention magnitude fixed to baseline. Report clean exact accuracy by cell.

The repetition contrast measures replacing 100 supplied-code examples with 100 additional target examples while holding the overall model-level dose mix fixed. The variety contrast changes the number of auxiliary operations while holding the evaluated pair count and total auxiliary count fixed. The two contrasts support different causal interpretations.

## Execution

The pilot passed and all 24 runs were submitted. The confirmatory results are pending.

The deployed Modal controller saves the frozen plan, queues all 24 jobs after the shared baseline refit, and runs the factorial summary after the jobs finish. The baseline refit prefers H100 after a capacity delay. GPU workers prefer 80 GB A100s and allow H100 or L40S workers when needed, recording the GPU for each run. Checkpoints, raw evaluations, and status live on `jspace-p3-study-results`. The controller runs independently of the launch client.

```sh
modal volume get jspace-p3-study-results /geography-factorial-llama31-v1/status.json -
```

[Frozen follow-up plan](../results/p3/geography_followup_plan.json) · [Pilot records](../results/p3/geography_followup_pilot.json)
