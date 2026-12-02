# Original repeated vs. varied checkpoints

The table reports the prespecified practiced first-letter panel. An increase in removal loss
means that the country-subspace edit reduced correct-answer log odds more than matched random edits.
An increase in depth retention means accuracy fell less across the fixed layer-skipping masks.

| Outcome | Contrast | Estimate | 95% interval | Familywise 95% interval |
| --- | --- | ---: | ---: | ---: |
| Country removal, logits | fixed minus base | +0.23 | [-0.08, +0.75] | [-0.15, +1.07] |
| Country removal, logits | resampled minus base | +0.35 | [+0.02, +0.84] | [-0.03, +1.04] |
| Depth retention, percentage points | fixed minus base | +11.22 | [+6.36, +16.39] | [+5.04, +17.84] |
| Depth retention, percentage points | resampled minus base | +15.58 | [+10.62, +20.50] | [+9.34, +21.83] |

## Supporting checks

| Outcome | base | fixed | resampled |
| --- | ---: | ---: | ---: |
| practiced, clean accuracy (percentage points) | 100.00 | 100.00 | 100.00 |
| practiced, original removal accuracy (percentage points) | 100.00 | 99.39 | 99.91 |
| practiced, original random accuracy (percentage points) | 100.00 | 100.00 | 100.00 |
| practiced, original rescue (logits) | 0.19 | 0.44 | 0.55 |
| practiced, original donor specificity (logits) | 1.85 | 6.00 | 5.59 |
| practiced, refit removal (logits) | 0.17 | 0.44 | 0.54 |
| new country, original removal (logits) | 0.29 | 1.29 | 0.91 |
| new country, depth (percentage points) | -50.35 | -47.14 | -39.21 |
| control, depth (percentage points) | -30.56 | -32.06 | -34.35 |

Interpret the removal contrast alongside the donor rescue, donor specificity, and accuracy checks.
Depth retention quantifies performance under externally imposed computation limits. Ordinary full-depth
execution still runs the same number of layers. These outcomes describe the tested country subspace
and intervention sites. The JSON contains the full depth curves and paired estimates.
