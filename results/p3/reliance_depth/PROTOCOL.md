# P3 follow-up on country-signal dependence and layer skipping

This evaluation tests two measurements using the saved endpoints of the original repeated-versus-varied experiment and the independently running repetition-by-variety experiment. The source volume and model cache are mounted read-only. The follow-up uses its own Modal app and writes to `jspace-p3-reliance-depth-results`.

## Panels and comparisons

Use the pinned Llama 3.1 model from both source plans, with the base checkpoint scored separately for each counterbalancing assignment. Use two new recipient phrasings on every first-letter country in the prespecified practiced and completely unseen panels. A separate 24-item first-letter-of-a-word panel checks whether changes in tolerance to layer skipping extend beyond geographic retrieval. It is simpler than the geography questions, so it is a specificity check. The technical pilot uses only the original 12 development countries and the word control panel for the base model and the first paired adapters. The original answer-copy control is excluded because the prior run found floor-level practiced first-letter accuracy.

The original cohort has four primary contrasts on the practiced panel, the endpoint-minus-base change in each of the two outcomes for each of the two schedules. The factorial cohort has six, the high-minus-low repetition, high-minus-low variety, and interaction on each of the two outcomes. Factorial outcomes are relative to the per-country baseline where relevant. Average prompt wordings within country. Hold the pairing and counterbalancing assignment fixed during stratified bootstrapping of training seeds. Cross it with independent exponential bootstrap weights on countries, sharing country weights across assignments. Report marginal 95% intervals and Bonferroni-adjusted 95% intervals within each primary family. Treat other panels, refitted lens results, donor checks, and the shape of the depth curve as diagnostics.

## Country-signal removal and restoration

Compute the top 16 components of centered, unit-normalized J-lens country directions across the eligible countries in each cohort. Using the original lens as the common primary basis, replace the projection of the last capital token at layer 7, 10, or 13 with the mean from separate, naturally phrased development prompts using the same recipient wording. Evaluate one site per run and pool the three sites with equal weight. Each of four random orthogonal, dimension-matched subspaces gets an edit with the corresponding per-item L2 norm. Repeat with the existing refitted lens as a sensitivity check.

The primary removal score is the correct next token's log odds against the rest of the vocabulary under matched random edits minus the log odds after country-signal removal. A positive value means selectively lower confidence after removal. Report absolute exact next-token accuracy as well. For rescue, replace the same projection with the one from a different question about the same country's language. Compare with the projection from a different country's language question with a different first-letter answer. These are diagnostic checks on country specificity. The two types of donor patch can create mixed activations, and stronger causal attribution requires converging evidence from these checks and removal.

## Computation budget test

Generate three prespecified nested block-skip patterns by sampling from blocks 4–27 with fixed seeds 4001–4003. At each pattern evaluate 2, 4, 8, and 12 skips, using identity blocks, the native model output head, equivalent prompts, and no extra task training. Pool accuracy difference from full depth over all twelve masks with equal weight. More positive values indicate more retention under externally imposed compute limits. Report the absolute accuracy curve as well, including the clean baseline, which helps identify floor effects and whether a change reflects broad robustness. This is an operational test of tolerance to reduced model depth on these inputs.

For the technical pilot, require at least 85% clean geography and word accuracy in every model, exact equivalence of no-op interventions, median random-edit norm error within 10%, finite scores for all arms, complete output for all twelve masks, and less than 10% median residual projection error after removal. Pilot checks target measurement validity. Their direction of effect is independent of the release criterion.

## Completion and retrieval

The Modal controller first pilots the study, then saves a report for the original checkpoint cohort. It monitors the existing factorial checkpoint study and starts that cohort automatically when the saved endpoints are available. The status, protocol, per-prompt raw output, and Markdown and JSON reports are written by Modal. Closing the launch client leaves the job running.

```sh
modal volume get jspace-p3-reliance-depth-results /status.json -
modal volume get jspace-p3-reliance-depth-results /original/report.md -
modal volume get jspace-p3-reliance-depth-results /factorial/report.md -
```
