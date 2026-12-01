# P3 geography refit benchmark and study budget

The Modal benchmark used the pinned Llama 3.1 8B Instruct weights in bfloat16 on 80 GB A100s. It compared the full Jacobian fit with the projected fit on identical WikiText passages and then scored the same 18 geography development prompts with both lenses. Each comparison covered all 95 country and answer tokens across layers 5–14. The adapted model came from a disposable 48-step LoRA run in the varied condition, using batch size 16 and the geography training prompts.

| Measurement | Original model | 48-step LoRA checkpoint | Acceptance criterion |
| --- | ---: | ---: | ---: |
| WikiText fit passages | 2 | 1 | Same passages for both methods |
| Full fit | 92.84 s | 50.16 s | |
| Projected fit | 2.19 s | 1.19 s | |
| Speedup | 42.3× | 42.3× | |
| Minimum direction cosine | 0.999914 | 0.999718 | ≥ 0.999 |
| Maximum relative direction L2 error | 1.31% | 2.39% | ≤ 3% |
| Mean absolute change in net swap effect | 0.020 logits | 0.032 logits | ≤ 0.05 logits |
| Maximum absolute change in net swap effect | 0.053 logits | 0.091 logits | ≤ 0.20 logits |

Both comparisons passed the four numerical criteria. Net swap effect is the concept edit minus the norm-matched random edit, averaged over the two foils and ten layers per prompt. The benchmark establishes numerical agreement for these swaps. At full scale, retain the held-out token-bank fidelity check on the baseline and trained endpoints.

The 128-direction projected fit took 34.47 s for 24 passages. A checkpoint sweep took 23.21 s for 52 evaluation prompts. [Raw timing and parity measurements](projected_refit_timing.json)
