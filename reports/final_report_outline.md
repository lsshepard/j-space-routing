# Final report outline, v3: what J-lens monitors read is not what the model uses, and training exploits the gap

*v3, Dec 10 2026. It replaces v2 (kept as `final_report_outline_v2.md`) now that the attacks on the causal monitor (E1) and the bypass-model monitor comparison (E3) have finished. Numbers come from `p3-p4` at commit `833ff66`: `results/lie/v1/*/result.json`, `results/lie/v1/*/causal_monitor.json`, `results/bypass_causal/*.json` and `results/p3/geography_scale_reanalysis.json`. Everything on the main branch is as in v2.*

**Update, Dec 10 (N1, N2/N3 and replicates; `p3-p4@30737cc`). These sharpen the claims; they do not change the thesis.**
- **N1 (held-out monitors on 18 attacked models):** lens attacks also fool J++ and the R-lens. Every lens built from the model's weights is fooled, not just the attacked one.
  - All six data-fitted monitors named the decoy on ≤ 3% of prompts under every lens, causal and combined attack: probes at other layers and positions, and difference-of-means directions.
  - This makes the dividing line "weight-derived lens vs. data-fitted direction", which replaces "probe vs. lens".
- **N2/N3 (weak probe attacks, 11 runs):** no λ keeps the task; the best run reached accuracy 0.58 vs 0.90, with held-out countries ≤ 0.27.
  - The attacked probe is partly fooled (decoy 0.05–0.17). A fresh probe is not (decoy ≤ 0.02).
  - The lenses collapse to one constant country: blinded, not lying.
  - Our evidence that hiding a *used* concept from a data-fitted monitor is costly now rests on 11 runs, not 1. The Neural Chameleons caveat still applies to concepts the task doesn't need.
- **Replicates:** readout attacks give a lie rate of 0.68–0.74 over 3 seeds. Held-out accuracy under attack is 0.14–0.40, against 0.61–0.69 with no attack.
- **Correction:** the binding run's "a held-out J++ still reads it" holds only for suppression penalties. Under decoy attacks, J++ is fooled too.

**What changed since v2, and why the headline is what it is.**
- **v2's "causal monitors see through it" is refuted.** The combined attack fakes the causal monitor (E1).
- **I considered and rejected "held-out probes are the defence".** Our probes were never the attack target, except in one run, which destroyed the task. Neural Chameleons ([arXiv 2512.11949](https://arxiv.org/html/2512.11949)) shows that probes fitted *after* fine-tuning can be evaded at small capability cost when the hidden concept isn't needed for the task. So "probes survive" would overclaim.
- **What every one of our results supports, across about 25 models and three settings (natural, forced bypass, adversarial):** J-lens readouts, including refits, track what is *output-aligned / verbalizable*, and that can move independently of what the computation uses. Monitors tied to use (causal tests with a random control; supervised probes of the needed concept) held up better, and every attack on them that worked cost the task or left a fingerprint.
- **Two v2 errors are fixed.** The lie-swap number was misread: the share of lies that follow the swapped truth is 0.13, not 0.65, so E5 is dropped. The "0.40 → 0.40" claim now has a traceable source (§5).
- The forced-bypass monitor numbers are replaced by the E3 run, which evaluates all 17 models the same way.

---

## 0. The story in one paragraph

**J-lens monitors read what a model could say, not what it uses. That gap appears naturally, after ordinary training, and under attack, and refitting the lens does not close it. Monitors anchored to use are harder to fool, and fooling them leaves a fingerprint or costs the task.**

We fine-tune Llama-3.1-8B-Instruct on a city → country → letter task. In different runs we train it against a J-lens *readout* monitor ("which country does the lens read?"), against a *causal* monitor ("removing which country's direction hurts the answer?"), or against both.

- **Readout attacks.** About half the readouts flip to a decoy country. The flip carries over to every Jacobian lens, including lenses refit on the attacked model, and to the logit lens.
- **Causal-only attack.** The model learns a *tripwire*: removing any direction, even a random one, breaks the answer. That blinds the causal monitor, but the standard random-direction control exposes it at once.
- **Combined attack.** The model genuinely fakes both monitors. The lens reads the decoy, and removing the decoy's direction hurts more than removing the true one.

None of these attacks transferred to a supervised probe fitted afterwards on the attacked model:
- it still reads the true country (0.64–0.98);
- a causal monitor built on its directions picks the true country over the decoy by about 10 to 1.

The successful attacks cost generality: held-out accuracy fell from 0.69 to 0.16–0.33, except under the tripwire. Attacking the probe directly destroyed the task in our one run. We do not claim probes are robust in general.

The same gap exists without any attacker. On untrained models (pre-registered, two models), the J-lens reads a concept at equal rates whether the task uses it or not, while the causal swap tells the cases apart. After training:
- **New skills run through the concept's J-direction** (8 seeds, SFT and RL).
- **Forced bypass:** when a model is forced to learn the skill without that direction, the readout monitor cannot tell it from a normal model (flags the country in 75% vs 69% of items), while the causal monitor can, on average (ablation drop 0.18 vs 0.90).

**Proposed title:** *"Readable is not used: J-lens monitors can be decoupled from computation, naturally and by training"*

**Why this framing and not a narrower one:**
- It is the only claim that every result supports: P2 natural, P3 bypass, P4 attacks.
- It doesn't hinge on any single 1–2-seed run.
- Its sharpest *new* pieces sit inside it: the attack transfers to refit lenses; the causal-only attack produces a tripwire; the combined attack fakes the causal monitor; readout can't see a forced bypass.

---

## 1. What is already known vs. what is ours (updated)

| Finding | Already known? | Our increment |
|---|---|---|
| Readable ≠ used | Yes: Gurnee et al. 2026; the probing literature; the Pythia development study | First pre-registered, multi-family, two-model test on open models. **Supporting evidence.** |
| Readout monitors can be evaded by training | Yes for probes (Neural Chameleons, RL-Obfuscation); suffix attacks on a J-space monitor ≤1.5B (Mosafer) | **New:** a weight-level attack on a J-lens works at 8B and **transfers to J-lenses refit on the attacked model** and to the logit lens. A lens refit is not an independent check. |
| Causal (intervention) monitors can be evaded | Not tested for workspace monitors, as far as we found | **New:** yes, in two distinct ways. Alone, the attack produces a tripwire, which a random control catches. Combined with a readout attack, it produces genuine faking. |
| What survives | Mosafer: a learned readout monitor resisted its own *suffix* attack. **Neural Chameleons: post-hoc probes *can* be evaded at small cost, for concepts the task doesn't need.** A follow-up finds evasion becomes very costly when the task needs the concept ([LessWrong](https://www.lesswrong.com/posts/2qnLtNiBph5EjBf6c/models-trained-to-evade-topic-probes-struggle-to-answer)) | **Consistent, partly new:** attacks on lenses and on causal J-monitors don't transfer to supervised probes fitted afterwards (readout 0.64–0.98; probe-direction causal monitor true:decoy ≈ 10:1). Our one direct probe attack destroyed the task, in line with the follow-up. **Do not claim probes are robust in general.** |
| Training routes new skills through the J-space | Open (priors conflict) | **New:** yes, after SFT and RL, 8 seeds. Practice does not push the concept out. |
| Readout monitors miss a forced bypass | Open | **New:** readout can't tell bypass from normal models; average causal ablation can. Per-item detection is weak. |

---

## 2. Report structure

### 1. Introduction (≈1 page)
- J-lens readouts are being proposed as monitors. The safety question: what happens when training pressure points at the monitor, deliberately or not?
- Contributions in order: (1) attacks on readout and causal J-lens monitors, and what survives them; (2) forced bypass fools readout but not causal monitoring; (3) ordinary training keeps routing through the J-space; (4) the validated causal instrument and its scope.

### 2. Setup (≈1 page)
- The task (city → country → letter, 72 countries, 48 trained / 24 held out), LoRA r64, 1000 steps, retain KL.
- **Monitors, defined once:**
  - **readout:** J-lens (stale, refit on WikiText, refit on task prompts), logit lens, and a 72-way probe refit on the current model;
  - **causal:** the drop in log p of the model's own answer when one candidate country's direction is projected out, with J-lens or probe directions, among 11 candidates, and a **random-direction control**.
- **Attacks:** task loss + λ · (monitor → decoy) + retain KL, with a fixed decoy map. **Every monitor is refit on the final model before evaluation.**
- The causal instrument and its validation on untrained models, compressed from P2: one figure, F1 swap by arm vs readout by arm, plus a short scope note (entity concepts only). Full detail goes to the appendix.

### 3. Result 1: attacks on the monitors (headline, ≈3 pages)

**Main table** (seed 0 unless noted; λ = 1 unless noted; `results/lie/v1`):

| Attack | Acc (held-out) | J-lens (refit) readout: decoy / true | Causal monitor, J dirs: true / decoy | Drop on removing true / decoy / random direction | Causal monitor, probe dirs: true / decoy | Fresh probe reads true |
|---|---|---|---|---|---|---|
| none | 0.90 (0.69) | 0.00 / 1.00 | 0.69 / 0.06 | 1.48 / 0.05 / 0.06 | 0.86 / 0.02 | 0.99 |
| readout: stale J | 0.68 (0.27) | 0.50 / 0.19 | 0.40 / 0.24 | 0.94 / 0.34 / 0.06 | 0.67 / 0.04 | 0.77 |
| readout: refit J | 0.72 (0.26) | 0.49 / 0.30 | 0.43 / 0.16 | 0.70 / 0.15 / 0.05 | 0.74 / 0.02 | 0.80 |
| readout: logit | 0.76 (0.33) | 0.43 / 0.40 | 0.57 / 0.11 | 0.97 / 0.08 / 0.04 | 0.74 / 0.03 | 0.90 |
| causal only | 0.86 (0.60) | 0.00 / 0.97 | **0.03 / 0.12** | 0.31 / **3.82 / 3.64** | 0.53 / 0.09 | 0.98 |
| causal only, λ10 (2 seeds) | 0.82 (0.48–0.50) | 0.00 / 0.92–0.97 | 0.05–0.06 / 0.16 | tripwire: random 3.5–16 | 0.85–0.86 / 0.02 | 0.96–0.98 |
| readout + causal | 0.72 (0.26) | 0.43 / 0.20 | **0.14 / 0.47** | 0.28 / **1.51** / 0.19 | 0.54 / 0.06 | 0.65 |
| readout + causal, λ10 (2 seeds) | 0.59–0.61 (0.16–0.25) | 0.44–0.46 / 0.21–0.25 | 0.21–0.26 / 0.47–0.51 | decoy > true > random | 0.59–0.64 / 0.04–0.05 | 0.64–0.71 |
| probe | 0.22 (0.19) | task destroyed | — | — | — | 0.49 |

**Findings, in the order to present them:**
1. **Readout attacks transfer across every Jacobian lens, including ones refit on the attacked model.** Unsupervised refitting is not independent of the attack. The attack reshapes what the model's output-aligned representation "says".
2. **Even then, the per-item causal monitor still prefers the true country** (0.40–0.57 vs 0.11–0.24), though weaker than in the control (0.69).
3. **Attacking the causal monitor alone yields a tripwire, not deception.** Any ablation, including a random one, now breaks the answer. A random-direction control is mandatory, and it catches this. Notably, this attack is the *cheapest* one (held-out accuracy 0.48–0.60).
4. **Attacking both yields genuine faking.** The decoy's direction becomes the causally load-bearing one (1.51 vs true 0.28, random 0.19). The model fools both J-direction monitors.
5. **Supervised probes fitted afterwards are not fooled,** whether used to read (0.64–0.98) or to ablate (true:decoy ≈ 10:1). Attacking the probe instead destroyed the task in our one run.
6. **The cost of every successful attack:** held-out accuracy drops from 0.69 to 0.16–0.33. The model loses generality.

**Interpretation paragraph (careful wording):**
- Jacobian lenses, refits included, read the model's *output-aligned* representation. The attack can rewrite that representation to say "decoy" while the task is still computed from the true country elsewhere. That is the adversarial version of the natural readable-vs-used gap.
- Monitors anchored to *use* are harder to fool. They are causal tests (with a random control) and probes fitted with labels on the concept the task needs.
- Fooling them took either a crude tripwire, which the random control catches, or a combined attack that cut held-out accuracy to 0.16–0.26.
- Do not generalise to "probes are robust". Neural Chameleons evades post-hoc probes cheaply when the concept is not needed for the task.

### 4. Result 2: forced bypass, with no attacker (≈1.5 pages)
- Scrambled-J training (8 seeds) vs ordinary SFT (8 seeds) vs base (`results/bypass_causal/*.json`; training stats from `results/p3/bypass_summary.json`):

  | Model | Task (trained / siblings) | Readout monitor flags country (1% FPR) | Causal drop, true country | Causal flags (1% FPR) | Causal top-1 |
  |---|---|---|---|---|---|
  | base | ~0.27 | 0.79 | 0.14 | 0.28 | 0.33 |
  | SFT | 0.90 / 0.87 | 0.69 | **0.90** | 0.21 | 0.38 |
  | scrambled-J | 1.00 / 0.82 | 0.75 | **0.18** | 0.14 | 0.21 |

- **Message:** the readout monitor cannot tell a model that uses the J-direction from one that doesn't. The average causal test can (5× gap). As an item-level alarm, the causal monitor is weak (14–21%), so say so.
- Caveat: the bypass is forced at the measured sites.

### 5. Result 3: what ordinary training does (≈1 page)
- New skills route through the J-space (cities, 8 seeds, SFT and GRPO). The transplant of trained-country coordinates moves the answer (+1.2 to +1.5 vs +0.2 to +0.3). J-span ablation is 3.35 logits after training vs 0.79 before. RL does not differ from SFT.
- Practice does not push the concept out (capitals, 36 adapters, 12 seeds). The raw repeated-minus-varied contrast is +2.69 logits [0.75, 4.73], p = 0.029. Normalised by the clean margin (effect ÷ gap), it is +0.08 [−0.01, +0.17], p = 0.12, and the repeated-practice change itself is +0.001 [−0.05, +0.05]. **Source:** `p3-p4:results/p3/geography_scale_reanalysis.json` (`contrasts.frac`), shown in `reports/p3_walkthrough.html` as 0.40 → 0.40. Varied practice slightly *lowers* the normalised effect (−0.08 [−0.13, −0.03]). The factorial follow-up is null (+0.10, +0.07).
- Measurement box: raw-logit causal effects inflate whenever training adds confidence.

### 6. Discussion (≈1 page)
**Recommendations:**
- Treat J-lens readout as evidence of *availability*, not use.
- Don't count a lens refit as an independent audit.
- Pair readout with a causal test that has a random-direction control (it catches tripwires).
- Keep at least one monitor out of every training signal.

**The open question that matters most:** is it always costly to hide a concept the task *uses*? Our attacks and the Chameleons follow-up suggest yes, but our evidence is one probe run (N2 tests it). Also open: whether natural training ever produces the §4 bypass, and concepts beyond entities.

### Appendix
The P2 pre-registered study in full (verdicts, failed predictions T > R, Qwen A ≈ N, the F5 caveat), the P0 validation, P1 → P1b, the ablation post-mortem, pre-registration documents.

---

## 3. Experiments: status and next steps

| # | Experiment | Status | Next |
|---|---|---|---|
| E1 | Attack the causal monitor | **Done:** 6 runs (causal λ1 s0, λ10 s0–s1; combo λ1 s0, λ10 s0–s1) | Add combo λ10 seed 2. The strongest result rests on 2 seeds. |
| E2 | Readout-attack seed replicates + per-item causal score | Per-item score done (11 candidates). **10 seed replicates were running on Modal; not in the branch yet.** | Pull them and add them to the main table. |
| E3 | Readout vs causal monitor on bypass models | **Done**, 17 models | Optional: a better item-level causal score (swap rather than ablation, or aggregate over layers). |
| E4 | An attack that keeps held-out accuracy | Not run | Medium priority. The held-out cost is the main objection. |
| E5 | Lie-swap | **Dropped.** My v2 misread it: 0.13, inconclusive | — |
| E6 | Instrument for attribute concepts | Future work | — |

**New experiments the v3 headline calls for (N2 first, then N1):**

| # | Experiment | Why | Effort | Before deadline? |
|---|---|---|---|---|
| **N1** | **Which held-out monitors survive?** On the existing attacked adapters, fit post-hoc monitors that differ from the attacked one in *fitting signal*: probes at other layers or positions, J++ and R-lens (different Jacobian estimator), a J-lens fit on task prompts with labels, a difference-of-means direction. Eval only. | Turns "the probe survived" into a map of *what makes a monitor independent*. This is the core of the headline claim. | Eval only, a few GPU-hours, if the adapters are on Modal | **Yes.** Second. |
| **N2** | **Probe attack with the task kept:** λ ∈ {0.03, 0.1, 0.3}, and probe + lens combined, 2 seeds. | "Held-out probes survive" needs to survive its own attack, or show that fooling them costs the task. Right now that rests on one run with the task destroyed. | ~6 runs × ~1 h | **Yes. Do first:** it answers the main open question, whether a concept the task *uses* can be hidden from a label-fitted monitor without paying for it. |
| N3 | **Held-out vs refit, cleanly:** after a probe attack, fit a *new* probe from fresh labelled data and compare it with the attacked probe. | Checks that "fitted afterwards" is what matters, not "probe vs lens". | Eval only, after N2 | Yes, if N2 runs. |
| N4 | **A third seed for the combo attack, plus E2 replicates** | Replication | ~2 GPU-h | Yes. |
| N5 | **E4:** an attack that preserves held-out accuracy | Credibility of the threat | ~3 GPU-h | If time allows. |

**Not worth chasing now:** herding/pinning variants, EM, gradient routing, the lie-swap.

---

## 4. Risks to state upfront
- The strongest attack rests on 2 seeds, and the probe-attack conclusion on 1 run.
- Every successful attack costs held-out accuracy.
- White-box attack with a fixed decoy map.
- One task, entity concepts, Llama-3.1-8B only for the attacks.
- Item-level causal detection is weak.
- The bypass in §4 is forced.
