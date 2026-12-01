# P3 arithmetic practice study

P3 tests whether repeated practice reduces the causal effect of intervening on the intermediate sum in `(a + b) * c`, compared with varied practice. The original J-lens and repeated-vs-varied contrast on practiced calculations in unseen wording are the primary analysis. Matched refits at step 0 and the endpoint test whether recalibration restores the effect.

## Run the development gate first

```sh
python -m jsr.p3 --device cuda --out results/p3/arithmetic_baseline.json
# Or use one Modal GPU from a configured Modal workspace
modal run scripts/modal_p3.py
```

Run on Llama-3.1-8B-Instruct (the ungated mirror also used for P0). Use 48 development items over eight operand pairs, the unseen wording, layers 5–14 at the addition cue, and two same-multiplier foils per item. The baseline passes if full-number accuracy is at least 85%, the mean swap effect above a magnitude-matched random edit is at least one logit, and the lower endpoint of the operand-pair bootstrap interval is positive. Treat the interval as a development diagnostic with eight blocks. Answer-direction swaps are a separate control. The saved result contains prompts, generated answers, raw scores, and per-position edit magnitudes. Keep the baseline separate from all four post-training test sets. A failed gate means that this intervention protocol is not yet ready for the training experiment.

## Training and checkpoints

The arithmetic configs use `balanced_arithmetic: true`. The repeated and varied streams contain 36 and 180 calculations respectively, with equal marginal exposure to each operand pair, multiplier, and training wording at every scheduled checkpoint. The control copies numeric targets from both schedules. All three runs optimize final-answer cross-entropy only.

After the baseline gate, time a short engineering run before launching the full study. Use seeds 0, 1, and 2 for the paired comparison. Hold `split_seed` fixed across the three conditions in each pair, and use a fresh output directory for each run. Use checks and timings from the development stage when freezing the exact protocol.

```sh
python -m jsr.train experiments/p3/arithmetic_fixed.yaml --set seed=0 out_dir=runs/p3/arithmetic_fixed_s0
python -m jsr.train experiments/p3/arithmetic_resampled.yaml --set seed=0 out_dir=runs/p3/arithmetic_resampled_s0
python -m jsr.train experiments/p3/arithmetic_control.yaml --set seed=0 out_dir=runs/p3/arithmetic_control_s0
```

`split.json` records all training and evaluation compositions. Training logs include cumulative prompt and target token counts.

## Checkpoint evaluation and paired analysis

```sh
python -m jsr.evaluate runs/p3/arithmetic_fixed_s0 --device cuda --refit --alternate-positions
# Run the same evaluation for each other condition and seed.
python -m jsr.p3_analyze runs/p3/arithmetic_{fixed,resampled,control}_s{0,1,2} --out runs/p3/contrasts.json
```

Checkpoint evaluation reads the saved split. At each checkpoint it scores practiced items in held-out wording, held-out multipliers, new operand pairs with familiar sums, and new sums. It counts practiced-answer errors on multiplier holdouts. It saves single-layer swaps, actual-norm-matched random controls, answer swaps, clean confidence, and full generated numbers. The endpoint also gets a fixed edit-magnitude analysis using the step-zero magnitude for each item, partner, layer and cue token. `--alternate-positions` adds cue-end and final-position checks for practiced items. `--refit` fits at step zero and the endpoint, using disjoint generic text for fit and validation, and applies the refitted lens to the same causal evaluation.

The analyzer pairs conditions by training seed and split seed and computes `(final - baseline)_fixed - (final - baseline)_varied`, plus the comparison against unrelated fine-tuning. Item bootstrap intervals are conditional on a particular fitted pair of models. Report each training seed's estimate. Use performance on the trained questions and multiplier holdouts to distinguish a specific shortcut from a more general change. A swap demonstrates sensitivity to the tested intervention. Stronger claims of necessity would require a separate ablation experiment.

## Inference-only activation patching follow-up

```sh
modal run scripts/modal_p3.py::patch_arithmetic
```

Use the equation-style arithmetic wording from the earlier diagnostic. Split sums 12–47 into two disjoint groups of 18. For each operand pair in a group, use receiver multipliers 2 and 3. The donor has different operands and multiplier 5 or 7. Its actual answer is distinct from the transported answer (donor sum times receiver multiplier) and the receiver's correct answer. A second donor uses different operands that give the receiver's sum, with the same alternate multiplier as the changed-sum donor. All answer options are single Llama numeral tokens at the answer boundary.

Scan layers at four locations using actual donor residual activations. Select the primary site before the confirmation set is evaluated, among the addition cue and closing parenthesis. Prefer sites where the patch raises the transported answer's log-probability and favors it over the donor's own answer. Among those, maximize the transported-answer logit shift over the same-sum control. The multiplier and final-prompt sites provide exploratory comparisons, since the donor activation there has already seen its own multiplier. Evaluate the selected sites on the disjoint sum split. Keep the original 85% clean accuracy and one-logit magnitude thresholds for the diagnostic gate. Report the block bootstrap interval over recipient operand pairs and all-items metrics, plus a sensitivity analysis restricting to correctly answered recipients and donors.

At the selected sites, compare the ordinary J-lens swap, the same direction scaled to the full donor edit's magnitude, and a random edit of that magnitude. Decompose the donor edit into the projection onto the two J-lens numeral directions and its complementary component. A strong full patch with a weak J-lens swap motivates replacing or recalibrating the initial P3 measurement. Treat a strong addition-cue patch as an input-transfer control. It includes the literal operands, so it can succeed by giving the model new operands to add. The closing-parenthesis patch tests transfer from a single token that has seen both operands but cannot attend to the multiplier. Even there, the full residual may carry the operands or another sufficient signal alongside the sum. This command uses inference mode on the original model and fits no adapters.
