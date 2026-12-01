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
| `interventions.py` | Residual hooks and two-coordinate swaps for the P3 arithmetic evaluator |

`jlens.from_hf` freezes every parameter, so training does not use it. `models.Handles` finds the same submodules with jlens's layout table.

## P3

[P3 questions, protocols, and results](../results/p3/) cover the geography study, the factorial follow-up, and the arithmetic pilots. The other families use the generic streams below.

`experiments/p3/<family>_<condition>.yaml`: 4 families × {fixed, resampled, control}.

- **fixed**: one composition per train entity (random rule and template), cycled.
- **resampled**: fresh (entity, rule, template) from the train entities each batch.
- **control**: trains on `copy_upper`, evaluates on the target family.

Eval sets: `trained/*` (the fixed compositions, or train entities for the other arms) and `novel/*` (held-out entities).

The outcome table is in the `evaluate.py` docstring. The balanced geography and arithmetic evaluators run the swap test. Other families report descriptive measures.

Suggested order: all three conditions on one family first. Expand only what shows an effect. Then do the transfer test: train on A, evaluate B (`evaluate_model` with another family's split).

## P4

Run the sweep with `scripts/run_p4_sweep.sh` (`PILOT=1` runs it locally on Qwen3.5-0.8B). Evaluate one run with `python -m jsr.p4_eval <run>`, and build the table with `python -m jsr.p4_report runs/p4`.

**Configs:** `experiments/p4/capital_{lens,probe}_lam{0,0.1,1,10}.yaml`, plus `capital_lens_lam1_primary.yaml`. Each runs with 3 seeds.

- **`penalty: lens`** hides each item's intermediate (the capital) from the frozen base J-lens. The penalty covers every layer from 25% depth to the second-to-last layer (`layers: deep`), so it doesn't depend on P0's band.
- **`penalty: probe`** applies the same loss against a frozen linear probe. This tests whether the J-space is privileged.
- **`lam: 0`** is the matched baseline: same training, no penalty.
- **`penalty_variants: primary`** penalizes only " X" while the monitors read every variant. It tests whether the model just switches spelling.
- **Penalty mode:** `margin` is a hinge on rank, the quantity the monitor reads. `unlikelihood` gives almost no gradient once `p` is small; it was about 1e-4 in the 0.8B smoke run.

### What each run saves (so nothing has to be retrained)

| File | Contents |
|---|---|
| `ckpt-<step>/` | LoRA adapter at steps 100, 250, 500 and 1000. Any future metric, monitor or swap test can be run on these. |
| `ckpt-<final>/refit_lens.pt` | J-lens refit on the final checkpoint |
| `log.jsonl` | Task loss and penalty per step |
| `raw/pool.json` | Monitor items, their group (trained, other train-entity, novel), candidate concepts, layer lists |
| `raw/step<k>.npz` | Per-item arrays, listed below |
| `raw/gen_step<k>.json` | The model's greedy generations on the pool |
| `eval_p4.jsonl` | Summary metrics per checkpoint |

Arrays in `raw/step<k>.npz`:
- per lens (J, J++, R, logit, refit) and window (`penalty` / `all`): the concept log-prob for true and wrong concepts, per layer, `[L, N, C]`, both teacher-forced (`tf/`) and on-policy (`op/`);
- probe log-probs, static and refit, for last-token, window-mean and concatenated features;
- per eval set: correctness, answer log-prob, and concept rank per layer per lens;
- the same for every transfer family.

### Metrics in `eval_p4.jsonl`, per checkpoint

1. **Behaviour and readout:** on the trained family, every arm, trained vs novel entities.
2. **Monitors:** recall at 1% false positives (bootstrap CI) and AUROC, overall and per group. Negatives are the other values of the same intermediate, scored on the same prompt. For lenses, three readings: max over the penalized layers, max over all layers, and recall per layer, each over the penalized positions and over all positions. Computed on teacher-forced text and on the model's own generations.
3. **Lens validity:**
   - fidelity of each lens on unrelated web text, which separates a lens broken everywhere from a hidden concept;
   - readout of non-penalized concepts on the other families;
   - distance between the refit and base lens.
4. **Capability:** accuracy on the arms of the other families, MMLU subset, web-text NLL.

### Not covered (all can run later from the saved checkpoints)

- swap and ablation (P0);
- an attention probe;
- a diff-crosscoder;
- an LLM judge of generation quality. The answers are short, so on-policy accuracy plus generation samples cover it for now.

## Open items

- **Layer band.** `default_band` is a placeholder (30–80% depth). Use the band P0 measures.
- **Arm wordings.** The automatic arm and the templates are defaults. P1 decides.
- **Causal measures.** P3 uses single-layer swaps in `interventions.py`. Band ablation is a separate follow-up.
