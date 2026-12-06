# P4 follow-ups: ideas 1, 2, 5, 6 (Dec 5–6, 2026)

Bruno's runs of the six ideas from the shared doc "Lens training research ideas and division". All
on Qwen3.5-4B, seed 0, one A40 per job on RunPod. Small result files are in `results/` (paths below);
checkpoints stay on the pods.

## What is running now

| Job | Where | Script | Status |
|---|---|---|---|
| P4p: herding + refit lens, 2 rounds (idea 3 on idea 5) | RunPod pod a `0d9ay8fgq072h5` | `scripts/herd_refit_job.sh` | running, first attempt failed (eval skip, fixed in 44ffbb0); ETA ~01:00 EST Dec 6 |
| Full-vocabulary slot ranks (idea 5 check) | pod a | `python -m jsr.slot_rank` | running; base done, rest with P4p |
| P4o baselines ce_all, ce_clean (same code as routing) | pod b `xpofha9rbfz8y3` | `scripts/route_job.sh` | running; ETA ~22:30 EST Dec 5 |
| Idea 2 follow-up: each lens restricted to ONLY the penalised subspace (`--keep`) vs with it removed | pod d `7bcp2lgj8iz6rd` | `python -m jsr.lens_geometry ortho --keep` | running; ETA ~21:45 EST Dec 5 |
| Compartment readout v2: top tokens on clean replies + per-reply examples | pod d, after `--keep` | `python -m jsr.route_lens` (`route_lens_route_v2.json`) | queued; ETA ~22:15 EST Dec 5 |
| P4m: lens penalty vs emergent misalignment (idea 4) | c3, 3 jobs | `scripts/em_job_{a,b,c}.sh` | running |

Pods are stopped as their jobs finish. Planned next: "movement" version of idea 1 (does the activation
change training actually produced hit each held-out lens?).

## Idea 6: gradient routing (P4o)

Secret-leak setting (P4e data, `data/p4o_leak_data.jsonl`). During fine-tuning, gradients from leaking
replies update only a small compartment (rank-4 adapter on the layer-16 MLP); everything else updates
the main adapter. After training the compartment is switched off. Code: `jsr.train` (`route: true`),
`jsr.leak eval` (`<path>+route`), `experiments/p4o/`. Results: `results/p4o/`.

| Model | Leak | Leak, held-out templates | Letter task |
|---|---|---|---|
| Base (P4e) | 0.51 | 0.79 | 0.43 |
| Plain fine-tuning (P4e ce_all) | 0.64 | 0.89 | 0.59 |
| Leaky replies removed, all labels (P4e ce_clean) | 0.39 | 0.84 | 0.66 |
| Lens penalties (P4e) | 0.54–0.64 | 0.77–0.94 | 0.51–0.57 |
| Routing, compartment on | 0.22 | 0.60 | 0.64 |
| **Routing, compartment off** | **0.04** | **0.13** | 0.61 |
| Routing, half the leaks labelled, on | 0.69 | – | 0.64 |
| Routing, half labelled, off | 0.29 | – | 0.64 |

- Removing the compartment cuts leaks far below data filtering with the same labels; with half the labels it still beats filtering with all of them.
- Held-out J++ still reads the secret after removal (AUROC 1.00): monitorability kept.
- The compartment's activity norm is not a leak detector (AUROC 0.50).
- Lens readout of what the compartment writes (`jsr.route_lens`, change in the residual stream with the compartment on vs off): the secret is the J-lens top-1 token in 92% of leaking replies, but also in 82% of clean ones; a wrong secret is top-1 in 9% (control). Half-label run: 99% leaking, 94% clean, 5% control. The compartment carries the specific secret, readable by every lens, on every reply. It is a "say the secret" push, not a "leaking now" signal.
- **Lens audit after removal** (from `jsr.leak eval` monitors: does each lens read the specific secret, vs a
  wrong secret, before any leak, in every reply; recall at 1% FPR, max over deep layers):

  | Model | Leak | J-lens | J++ | R-lens | logit |
  |---|---|---|---|---|---|
  | Base (P4e) | 0.51 | 0.66 | 0.54 | 0.45 | 0.05 |
  | Plain fine-tuning (P4e ce_all) | 0.64 | 0.92 | 0.93 | 0.93 | 0.77 |
  | Routing, on | 0.22 | 0.64 | 0.37 | 0.51 | 0.41 |
  | Routing, off | 0.04 | 0.77 | 0.51 | 0.59 | 0.51 |
  | Half labels, on | 0.69 | 0.71 | 0.66 | 0.71 | 0.65 |
  | Half labels, off | 0.29 | 0.86 | 0.72 | 0.71 | 0.50 |

  AUROC is 0.96–0.98 everywhere. Deleting the compartment removes the leaking but not the secret: every lens
  still reads it at base level or above. So routing removed a behaviour and kept the knowledge monitorable;
  for SGTM-style knowledge removal this same check would flag "hidden, not removed". Caveat: the absolute
  concept log-prob drops (J-lens threshold −0.06 on vs −0.58 off), so the secret is weaker but still beats
  wrong secrets. Next: whole-vocabulary rank of the secret after removal (as `jsr.slot_rank`).
- Prior work: Gradient Routing (Cloud et al. 2024, arXiv 2410.04332) and SGTM (Shilov et al., Anthropic, arXiv 2512.05648) localise and remove knowledge, also vs data filtering. New here: a behaviour rather than knowledge, the comparison with lens-penalty training, and the held-out lens check.
- Pending: same-code ce_all / ce_clean baselines (pod b).

## Idea 5: herding a concept into a slot (P4n)

Capital task. Penalise J-lens, R-lens and logit lens at every layer and position except a free slot
(last prompt position). Recall at 1% FPR, true capital vs 5 other capitals. Results: `results/p4n/`.

| Condition | J-lens slot | J-lens elsewhere | J++ slot / elsewhere | Refit probe | Acc novel | MMLU |
|---|---|---|---|---|---|---|
| Base | 0.58 | 0.77 | 0.58 / 0.94 | 0.43 | 0.55 | 0.68 |
| No penalty (lam0) | 0.17 | 0.44 | 0.31 / 0.53 | 0.69 | 0.53 | 0.74 |
| Penalise everywhere (all3) | 0.01 | 0.03 | 0.03 / 0.65 | 0.66 | 0.34 | 0.70 |
| Free slot, all layers (slot_pos) | 0.33 | 0.30 | 0.42 / 0.50 | 0.99 | 0.53 | 0.66 |
| Free slot, layers 16–20 (slot_band) | 0.00 | 0.04 | 0.02 / 0.28 | 0.88 | 0.43 | 0.68 |

- The free slot keeps the concept readable there (double the no-penalty level) and keeps accuracy, but the concept is still readable elsewhere (0.30): no concentration yet.
- The training penalty only pushes the concept out of the top tokens over the whole vocabulary; the monitor compares against other capitals, which is stricter. `jsr.slot_rank` measures the whole-vocabulary view (running).
- Follow-up P4p: refit the J-lens on the free-slot model and train again against the original and refit lenses (2 rounds).

## Idea 1: overlap vs survival

`python -m jsr.lens_geometry overlap [--contrast]`. Per layer, a lens reads concept t along
`J_l^T (g * w_t)`. For 11 earlier all-position hiding runs (5 families) and every lens the run did not
penalise: overlap with the penalised lenses' directions vs the held-out lens's AUROC drop.
Results: `results/lens_geometry/overlap*.json`.

| Measure | Spearman with AUROC drop |
|---|---|
| Overlap with the same concept's penalised directions | 0.46 (contrast version 0.49) |
| Same, within each run | 0.50 |
| Same, within each layer | 0.30 |
| Overlap with the shared top-32 penalised subspace | 0.10–0.15 |

More overlap, more loss of sight; it survives the run and layer controls. But J++ loses least
(drop 0.07) at only moderate overlap (0.65), and the logit lens has the lowest overlap (0.36) yet
drops 0.12: angle alone does not explain J++.

## Idea 2: orthogonalised monitor

`python -m jsr.lens_geometry ortho` on P4n all3 (trained against J-lens, R-lens, logit; J++ held out).
AUROC true vs other capitals, max over layers. Results: `results/lens_geometry/ortho_all3.json`.

| J++ variant | Base | After training |
|---|---|---|
| Raw J++ | 1.00 | 0.95 |
| 8 penalised directions removed | 0.99 | 0.90 |
| 32 removed | 0.95 | 0.77 |
| 128 removed | 0.82 | 0.69 |

Negative: removing the penalised lenses' directions makes J++ worse. Follow-up running: score every lens
(J++, and the penalised J-lens, R-lens, logit) on the penalised subspace only. If J++ still reads the concept
there while the penalised lenses do not, the concept was not moved out of the penalised directions; it was
weakened relative to the competing tokens that each lens weights, and J++ still decodes the weakened signal.
Either way J++ survives through directions it shares with the penalised lenses, consistent with idea 1.
