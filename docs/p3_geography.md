# P3 geography practice study

[Confirmatory study protocol](p3_geography_study.md) records the expanded design. The sections below document the original pilot and its commands.

The model sees a capital and must infer the country. It then reports the country's canonical language or the first letter of the country's name. For example, the cue `Lima` evokes `Peru`, which maps to `Spanish` in one operation and `P` in the other. The J-lens swap exchanges country-associated directions at the capital tokens. It measures the score shift toward the answer for the alternate country under the same operation. The inventory and two-language training prompt forms come from [P1b F2](https://github.com/lsshepard/j-space-routing/blob/46261a3641bb2aaf96b2e2f2c3cf5f1f58aa5846/jspace/p1_data.py). The inventory uses exactly one canonical target per country. Some countries have other valid language answers under a broader rubric.

## Baseline and prompt parity

```sh
modal run scripts/modal_p3.py::pilot_geography --out results/p3/geography_two_operation_baseline.json
modal run scripts/modal_p3.py::pilot_geography_training_pool --out results/p3/geography_two_operation_training_pool.json
```

Both commands only run inference on the original Llama checkpoint. The first uses nine development countries excluded from training and the final evaluation sets. It scores both training wordings and the reserved evaluation wording. The gate is applied for every operation in the pooled training wordings and separately in the reserved wording. It requires at least 85% exact generated answers, a mean causal shift at least +1.0 logit above the matched random edit, and a positive lower endpoint of the country-block bootstrap interval. The second command scores every literal geography prompt used by the repeated and varied training schedules at step zero. Its output is supplementary to the development gate.

The answer includes its leading space. The scorer checks that its target is one token and that the prompt and target IDs exactly match the trainer's `encode_items` output. Greedy answer accuracy compares the case-sensitive first generated sentence with the canonical target after removing outer whitespace and the terminal punctuation. The intervention metric compares target versus foil **logits** before and after editing. The random control matches the actual change in the residual stream, and answer-direction swaps assess output sensitivity. The raw outputs retain complete generated continuations, both answer IDs, per-layer scores, and edit magnitudes. Each test uses layers 5–14, two different foil countries per prompt, and the capital cue.

## Balanced exposure and held-out tests

- **Repeated.** Each of 24 countries is paired with one operation. Both phrasings are used for every calculation.
- **Varied.** Sixteen of those same countries get both operations. The other eight receive the same single operation as in repeated training. Duplicate their rows in each full cycle so every country appears equally often across arms. Both arms see each operation and each wording equally often at the scheduled checkpoints.
- **Control.** Copy provided answer words and letters sampled from both schedules. The model receives no capital or intermediate country to infer.
- **Practiced.** The 16 countries where the schedules differ, using the repeated condition's operation with unseen wording. This is the primary endpoint.
- **Held operation.** The other operation for the eight countries where exposure was matched. Each operation also appears in training for other countries. Track how often the model emits its practiced answer instead.
- **Matched exposure.** The practiced operation of those eight countries with unseen wording. This helps check whether training with different schedules elsewhere has an effect even when the item received the same exposure.
- **New countries.** Both operations on 10 countries excluded from both training streams and development.

The step-zero training pools contain 48 unique prompts for repeated practice and 80 for varied practice, counting both templates. The proposed schedule has 360 updates at batch size 16 and saves checkpoints at steps 48, 96, 192, and 360. The manifests, token counts, paired analysis, and lens refits follow the same protocol as the arithmetic implementation.

[Inference pilot results](../results/p3/geography.md) include the screening decision and the exact training-prompt measurements.

## Commands for the later training study

```sh
python -m jsr.train experiments/p3/geography_fixed.yaml
python -m jsr.train experiments/p3/geography_resampled.yaml
python -m jsr.train experiments/p3/geography_control.yaml
python -m jsr.evaluate runs/p3/geography_fixed_s0 --device cuda --refit --alternate-positions
```

Apply the evaluator to each condition and pair the runs with `python -m jsr.p3_analyze`. Use fresh output directories for each training seed. The primary estimate is the change from baseline in the repeated group minus the change in the varied group. Report the paired estimates both pooled and by operation, the clean accuracy, and both original and refitted lens results. Inspect the answer-direction control by operation when interpreting the intermediate swap.

## Checkpoint refits

For geography, `--refit` now computes the country and answer directions directly. Each direction is the final unembedding row applied to the Jacobian, with the same position mask and per-passage averaging as the full fit. The evaluator uses these directions for the same concept and answer swaps and saves a step-zero fit shared by runs with the same model, corpus, layers, and token bank. Use `--refit-method dense` to run the full Jacobian fit.

The projected fit supports ranks within the fixed geography token bank. The evaluator measures held-out next-token fidelity for both lenses within this same bank and reports the original lens’s full-vocabulary fidelity separately.

[Projected versus dense refit benchmark](../results/p3/projected_refit_timing.md)
