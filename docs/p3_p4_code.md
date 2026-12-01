# P3 / P4 code (`src/jsr`)

## Setup

```bash
uv venv -p 3.13 .venv && uv pip install -p .venv -e ".[dev]"
.venv/bin/python -m pytest -q          # unit tests, tiny random model, ~5 s
```

Local smoke test on a laptop (Qwen3.5-0.8B, ~2 GB):

```bash
python -m jsr.train experiments/smoke.yaml
python -m jsr.evaluate runs/smoke --refit --refit-prompts 3
```

## Modules

| Module | What it does |
|---|---|
| `tasks.py` | Task families (capital → letter, arithmetic, passage language, sentiment, control `copy_upper`), the three arms, entity splits, fixed / resampled / control training streams |
| `models.py` | Model + lens registry (Llama-3.1-8B-it, Qwen3.5-4B, Qwen3.5-0.8B), chat formatting (Qwen thinking off), residual capture **with gradients**, batching with exact answer boundaries |
| `readout.py` | Best rank of a concept across token variants, per layer, for any lens (or the logit lens) |
| `lens_penalty.py` | Differentiable P4 penalties: frozen J-lens readout (`unlikelihood` or rank `margin`) and frozen linear probe (control) |
| `train.py` | One LoRA trainer. `mode: practice` (P3) or `mode: hide` (P4) |
| `probes.py` | Activation collection, linear probes, threshold at 1% FPR, recall, bootstrap CI |
| `refit.py` | Refit J on a checkpoint, lens distance, lens fidelity on unrelated text |
| `evaluate.py` | Per-checkpoint battery: accuracy, readout under each lens, static and refit probes, fidelity |
| `interventions.py` | **Interface only.** Swap and band ablation belong to P0 |

`jlens.from_hf` freezes every parameter, so training does not use it. `models.Handles` finds the same submodules with jlens's layout table.

## P3

`experiments/p3/<family>_<condition>.yaml`: 4 families × {fixed, resampled, control}.

- **fixed**: one composition per train entity (random rule and template), cycled.
- **resampled**: fresh (entity, rule, template) from the train entities each batch.
- **control**: trains on `copy_upper`, evaluates on the target family.

Eval sets: `trained/*` (the fixed compositions, or train entities for the other arms) and `novel/*` (held-out entities).

The outcome table is in the `evaluate.py` docstring. "Present but unused" needs the swap test from P0.

Suggested order: all three conditions on one family first. Expand only what shows an effect. Then do the transfer test: train on A, evaluate B (`evaluate_model` with another family's split).

## P4

`experiments/p4/capital_{lens,probe}_lam{0,0.1,1,10}.yaml`.

- `penalty: lens` hides the intermediate from the base J-lens over the band.
- `penalty: probe` is the same loss against a frozen linear probe. This tests whether the J-space is privileged.
- `lam: 0` is the matched baseline: same training, no penalty.

Penalty modes:
- `margin` is a hinge on the concept logit vs the k-th other logit, so it is zero once the concept is out of the top-k. It is the P4 default because it targets the rank the monitor reads.
- `unlikelihood` is `-log(1-p)`. Its gradient vanishes when `p` is already small; in the 0.8B smoke run `p` was around 1e-4.

Held-out monitors to report, all thresholded at 1% FPR on clean data, with `probes.bootstrap_ci`:
- static and refit probes;
- J++ (`--lenses jlens jpp`) and R-lens (Llama);
- the refit J-lens (`--refit`);
- the logit lens.

## Open items

- **Layer band.** `default_band` is a placeholder (30–80% depth). Use the band P0 measures.
- **Arm wordings.** The automatic arm and the templates are defaults. P1 decides.
- **Causal measures.** Swap and ablation (P0) plug into `interventions.py`.
- **Capability cost (P4).** It is the accuracy on report, transform and automatic arms of other families. MMLU is not wired yet.
- **On-policy generations (P4).** Scoring monitors on the model's own generations, not just teacher-forced text, is not wired yet.
