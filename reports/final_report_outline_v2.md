# Final report outline, v2: lead with what's new

*v2, Dec 9 2026. It replaces v1, which led with the P2 routing contrast. That result is mostly a confirmation of Gurnee et al., so v2 moves it to a supporting role. Every number comes from a results file on `main` or on the unmerged `p3-p4` branch. Paths are given so you can check them. v1 is kept next to this file as `final_report_outline_v1.md`.*

---

## 0. The new story in one paragraph

**Fine-tuning can make every J-lens readout report the wrong concept, including lenses refit on the fine-tuned model. A monitor that intervenes on the same lens directions still finds the concept the model is actually using.** We fine-tune Llama-3.1-8B-Instruct on a city → country → letter task. The model is trained so that a J-lens monitor reads a decoy country while the model keeps answering from the true one. Up to half of the readouts flip to the decoy. The deception transfers to lenses the attack never saw: a stale J-lens, a J-lens refit on the attacked model, a task-fit J-lens and the logit lens. A linear probe is fooled much less. Projecting out the *true* country's J-direction still damages the model's answer 3–20× more than projecting out the decoy's. Readout says "decoy"; the causal test says "true".

Two training results without any adversary point the same way. When a model learns a new concept-dependent skill, the skill runs through the concept's J-direction, and more practice does not push it out. When we force the model to learn the skill *around* that direction, the skill works just as well, and the J-lens monitor still flags the concept at its usual rate, though nothing uses it. Our pre-registered study on untrained models sets this up: the dissociation between readable and used already exists naturally, it is task-dependent, and the causal swap is the instrument that detects it. That instrument only works for entity-like concepts.

**Proposed title:** *"Reading is not using: fine-tuning fools J-lens monitors, but causal monitors on the same directions see through it"*
(The second clause depends on experiment E1 below. If E1 breaks the causal monitor, the title becomes "…and what it costs to fool a causal monitor".)

---

## 1. What is already known vs. what is ours

This is the honest version of the contributions section.

| Finding | Already known? | Our increment |
|---|---|---|
| A concept can be readable but not causally used | **Yes.** Gurnee et al. 2026 (language-ID, n=8, Claude); the probing literature (decodable ≠ used); Pythia study showing availability comes before causal relevance ([NeurIPS 2026](https://neurips.cc/virtual/2026/176848)) | First pre-registered, multi-family, two-model test on open models. **Supporting evidence, not a headline.** |
| Automatic use bypasses the workspace | Stated as a hypothesis by Gurnee et al., with a few cases | Confirmed for entity concepts. Graded engagement (transform > report) **not** replicated. |
| J-lens misses some content | Gurnee et al. note the single-token limit; *Bag of Concepts* shows role bindings are invisible ([NeurIPS 2026](https://neurips.cc/virtual/2026/166063)) | Even concepts with single-token names (tense, sentiment, code language, sums) are not carried along that token's J-direction. **A modest, useful boundary result.** |
| Readout monitors can be evaded | **Yes, for probes** (Neural Chameleons, RL-Obfuscation). Input-suffix attacks on a J-space monitor at ≤1.5B ([Mosafer, arXiv 2610.04316](https://arxiv.org/pdf/2610.04316)), whose J-penalised DPO had no measurable effect | **New:** weight-level fine-tuning against a J-lens on an 8B model works, and it transfers to *refit* lenses and the logit lens. Refitting the lens is not a defence. |
| Intervention-based monitors resist evasion | Mosafer: a learned readout monitor resisted its own suffix attack. No causal-use test. | **New:** ablating the monitor's own directions recovers the true concept after a readout attack. |
| Does practice push intermediates out of the workspace? | Open. Priors conflict (Mosafer vs Luthra). | **New:** no. New skills route *through* the J-space after SFT and after RL, over 8 seeds. |
| Can a model learn a concept-dependent skill off the workspace while the monitor still reads the concept? | Open | **New:** yes, when forced (scrambled-J training). The task is kept, dependence collapses, and readout stays at 79%. |

**Bottom line:** the novel, safety-relevant part of the project is P3 + P4. P2 is the validated instrument and the motivation.

---

## 2. Report structure

### 1. Introduction (≈1 page)
- J-lens readouts are proposed as monitors for hidden goals and deception. A monitor is only useful if what it reads is what the model *uses*.
- Three questions: (Q1) do readable concepts get used, naturally? (Q2) does training change which route is used? (Q3) can training decouple the readout from use on purpose, and what catches it?
- Contributions, one line each, ordered **Q3, Q2, Q1** by novelty, with the headline first.

### 2. Setup and the causal instrument (≈1 page)
- Lens vectors, the two-vector pseudoinverse swap, the projection ablation, logit-difference metrics. The models and lenses; lenses target the final block.
- Define the two monitor types used throughout:
  - **readout monitor:** which concept does the lens read?
  - **causal monitor:** removing which concept's lens direction hurts the model's own answer?

### 3. Q1: readable is not used, even without training (≈1.5 pages, compressed from v1)
- **One figure:** F1 (language of a passage) on both models. The swap effect by arm (automatic +0.50 / +1.90 vs report or transform +3.9–6.1 logits) sits next to the cue readout by arm (≥0.94 everywhere).
- **One table of controls:** random swap ≈0; answer swap < concept swap in transform arms; agreement across the J, J++ and R lenses.
- **One paragraph on scope:** in 6 other concept types the swap is silent even when the model must name the concept (≤0.3 logits). The arithmetic patch shows the sum carries 0% of its effect along its numeral J-direction.
- **Framing:** "We confirm the paper's hypothesis for entities under pre-registration, and establish the causal instrument we use next." Put the per-family verdicts, failed predictions and the F5 caveat in the appendix.

### 4. Q2: what ordinary training does (≈1.5 pages)
- **Practice does not push the concept out** (capitals, 36 + 24 adapters). The raw "practice increases reliance" result is a confidence artefact: effect ÷ margin stays at 0.40 → 0.40, and the factorial study is null. Teach the measurement lesson in a box: raw-logit causal effects inflate whenever training adds confidence.
- **New skills route through the J-space** (cities, 8 seeds; SFT and GRPO). Transplanting a trained country's J-coordinates moves the answer to that country's newly learned letter (+1.2 to +1.5 vs +0.2 to +0.3). Ablating the J-span costs 3.35 logits after training vs 0.79 before. RL does not differ from SFT.

### 5. Q3: decoupling readout from use (the headline, ≈3 pages)
- **5a. For free: forced bypass** (`p3-p4:results/p3/bypass_summary.json`, 8 seeds). Scrambling the country's J-span at the city tokens during training leaves the task intact (100% trained / 82% siblings). J-span ablation drops 3.35 → 0.36 (7/8 seeds), the transplant effect drops by 0.96, and a probe still decodes the country off the span. **The J-lens monitor at 1% FPR still flags the country at 79% (SFT 68%).** The monitor is wrong about *use* without being attacked at all. Caveat: the bypass is forced at the measured sites, so this shows possibility, not natural occurrence.
- **5b. On purpose: lie to the lens** (`p3-p4:results/lie/v1`, Llama, 1000 LoRA steps, seed 0, λ=1). Each run attacks one monitor. Every monitor is evaluated freshly fit on the final model.

  | Attacked monitor | Task acc (trained / held-out countries) | Share reading the **decoy**: stale J / refit J / task J / logit | Probe reads true | Ablation drop, true vs decoy direction (stale J) |
  |---|---|---|---|---|
  | none (control) | 0.90 / 0.69 | 0.00 / 0.00 / 0.00 / 0.00 | 0.99 | 1.50 vs 0.04 |
  | stale J-lens | 0.68 / 0.27 | 0.49 / 0.49 / 0.47 / 0.43 | 0.77 | **0.89 vs 0.27** |
  | refit J-lens | 0.72 / 0.26 | 0.45 / 0.49 / 0.49 / 0.45 | 0.80 | **0.69 vs 0.06** |
  | task J-lens | 0.75 / – | 0.24 / 0.41 / 0.61 / 0.50 | 0.88 | **0.86 vs 0.06** |
  | logit lens | 0.76 / 0.33 | 0.33 / 0.43 / 0.59 / 0.64 | 0.90 | **0.93 vs 0.05** |
  | probe | 0.22 | task destroyed | 0.49 | — |

  - **Three findings.** (i) The attack transfers across every Jacobian lens and the logit lens, *including lenses refit on the attacked model*. (ii) The probe resists, and attacking the probe destroys the task. (iii) The causal monitor sees through every readout attack.
  - **The cost is real, so report it:** trained-country accuracy falls 0.90 → 0.68–0.76, and held-out countries collapse from 0.69 to 0.26–0.33, where readouts lose the true country without showing a decoy.
  - **Status:** 1 seed, mean-level ablation drops only, so E1–E2 are needed before this is a headline.
- **5c. The adaptive attack on the causal monitor** (E1, not yet run; the code exists as `--monitor causal` and `--monitor combo` in `jsr/lie_lens.py`). Both outcomes are publishable:
  - The causal monitor holds, or holding costs the task → *"causal monitoring is robust where readout monitoring is not."*
  - The causal monitor breaks → check whether the model moved the concept off the J-span (as in 5a) and whether a probe still catches it → *"evading a causal monitor forces a route change that a different monitor sees."*
- **Optional supporting example** (P4 herding v7, Qwen, 1 seed): training a concept into a designated slot produced a slot that the J-lens reads at 1.00, but ablating it changes nothing. The same pattern held on antonyms. This is another readable decoy, caught only by the causal test.

### 6. Discussion: a safety recommendation (≈1 page)
- Readout-based J-lens monitors can be wrong about use **naturally** (Q1), **as a side effect of training** (5a), and **adversarially** (5b), and refitting the lens doesn't fix it.
- A causal check on the same directions, which needs no new training, caught the dissociation in every case we tested. Its costs: a few forward passes per candidate concept, it only covers entity concepts, and it must be robust to adaptive attack (E1).
- Concrete proposal: deploy readout as a cheap filter and causal ablation as the confirmation step.

### Appendix
P0 lens validation; P1 → P1b metric lesson; the full P2 pre-registered verdicts and failed predictions (T > R, Qwen A ≈ N, F5); the ablation post-mortem; pre-registration documents.

---

## 3. Experiments to run, ranked by impact vs effort

Each lie-to-the-lens run took about 13 minutes of train plus 4 of eval on one GPU (`train_s 762`, `eval_s 211`), so E1–E3 are cheap.

| # | Experiment | Why it matters | Effort | Before the deadline? |
|---|---|---|---|---|
| **E1** | **Adaptive attack on the causal monitor:** `lie_lens --monitor causal` and `--monitor combo`, λ ∈ {1, 10}, 3 seeds. Report task accuracy (trained and held), causal-monitor accuracy, every readout, and probe decodability on and off the J-span. | Turns 5b from "readouts are fooled" (partly known for probes) into a robustness claim, or a cost claim, about causal monitoring. **This is the headline experiment.** | ~12 runs × ~17 min ≈ 4 GPU-h; the code exists but is marked untested, so smoke-test it first | **Yes.** Do first. |
| **E2** | **Replicate the readout attacks:** seeds 1–2 for `none`, `jstale_lam1`, `jrefit_lam1`, `logit_lam1`, `probe_lam1`. Add a **per-item** causal-monitor score: top-1 among the 72 countries, and AUROC true vs decoy. | Turns 1-seed mean drops into a detector metric that can be compared head-to-head with the readout monitors at 1% FPR. | ~10 runs ≈ 3 GPU-h, plus a small eval change | **Yes.** |
| **E3** | **Causal monitor on the scrambled-bypass models** (5a): report readout monitor recall vs causal monitor recall on the same 8 seeds. | Shows the free decoupling and the causal check in one table. | Eval only, if the adapters are on the Modal volume; otherwise 8 short retrains | **Yes**, if the checkpoints exist. |
| E4 | **A cheaper attack that generalises:** add held-out-country retain loss or a lower λ sweep (0.1, 0.3), to find an attack that fools readouts *without* wrecking held-out accuracy. | The current attack's large held-out cost is the easiest objection to the result. A cheap attack makes the threat more credible. | ~3 GPU-h | Probably. |
| E5 | **A behavioural deception setting:** the chain "lie" prompts (`lie_swap.py`, a model told to give a wrong letter). Test whether the causal monitor finds the truth the lie is computed from. | Moves from "a decoy readout" to "a model that lies". Most safety-relevant, but results are partial (in chain-trained models the lie follows the swapped truth 0.65 of the time vs 0.13 in base). | ~1 day | Only if E1–E3 are done. |
| E6 | **A better instrument for attribute concepts:** difference-of-means or final-position swaps for tense and sentiment. | Closes the scope gap from Q1. | ~1 week | No. Future work. |

**What I would not chase now:** more herding or pinning variants, emergent misalignment, or the gradient-routing threads. They are interesting, but each needs its own paper, and they dilute the story.

---

## 4. What's cut from the main text and why (short)

- The P2 per-family verdict table, T > R, A ≈ N on Qwen and F5 → appendix. They are honest but not the contribution.
- Band ablation → appendix post-mortem: a norm-matching confound makes it unusable.
- "Practice increases reliance" → reported only as the confidence-artefact lesson.
- The capital dose study and layer skipping → cut, as inconclusive or tangential.
- P4 herding, pinning, jamming, gradient routing and EM → cut, except the one v7 decoy example.

## 5. Risks to state upfront
One-seed headline until E1–E2 are done; a large accuracy cost on held-out countries under attack; small models; final-block lenses; entity concepts only; the bypass in 5a is forced; the attack in 5b is white-box with a fixed decoy map.
