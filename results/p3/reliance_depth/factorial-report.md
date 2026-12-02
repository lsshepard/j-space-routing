# Factorial repetition and variety checkpoints

The table reports the prespecified practiced first-letter panel. An increase in removal loss
means that the country-subspace edit reduced correct-answer log odds more than matched random edits.
An increase in depth retention means accuracy fell less across the fixed layer-skipping masks.

| Outcome | Contrast | Estimate | 95% interval | Familywise 95% interval |
| --- | --- | ---: | ---: | ---: |
| Country removal, logits | repetition | +0.02 | [-0.25, +0.29] | [-0.44, +0.45] |
| Country removal, logits | variety | +0.02 | [-0.21, +0.34] | [-0.33, +0.53] |
| Country removal, logits | interaction | +0.14 | [-0.32, +0.78] | [-0.47, +1.26] |
| Depth retention, percentage points | repetition | +0.93 | [-1.32, +3.15] | [-2.22, +4.13] |
| Depth retention, percentage points | variety | -0.30 | [-7.23, +6.46] | [-9.30, +8.41] |
| Depth retention, percentage points | interaction | -0.87 | [-6.30, +4.29] | [-9.15, +6.57] |

## Supporting checks

| Outcome | base | low-variety | high-variety |
| --- | ---: | ---: | ---: |
| practiced, clean accuracy (percentage points) | 100.00 | 100.00 | 100.00 |
| practiced, original removal accuracy (percentage points) | 100.00 | 99.96 | 99.39 |
| practiced, original random accuracy (percentage points) | 100.00 | 100.00 | 100.00 |
| practiced, original rescue (logits) | 0.14 | 0.36 | 0.38 |
| practiced, original donor specificity (logits) | 1.89 | 3.19 | 3.07 |
| practiced, refit removal (logits) | 0.13 | 0.38 | 0.50 |
| new country, original removal (logits) | 0.28 | 1.20 | 1.54 |
| new country, depth (percentage points) | -50.35 | -33.91 | -33.71 |
| control, depth (percentage points) | -30.56 | -32.99 | -29.66 |

Interpret the removal contrast alongside the donor rescue, donor specificity, and accuracy checks.
Depth retention quantifies performance under externally imposed computation limits. Ordinary full-depth
execution still runs the same number of layers. These outcomes describe the tested country subspace
and intervention sites. The JSON contains the full depth curves and paired estimates.
