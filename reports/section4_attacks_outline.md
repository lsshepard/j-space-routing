# Outline: your part of §4, "Can a model make the J-lens lie?"

*Covers only your work: the lie-to-the-lens attacks, the causal monitor, and the causal and combined attacks. Bruno's relocation, leak and penalty results are not included. Every number is checked against `results/lie/v1` on `p3-p4@833ff66`. The full numbers are in `section3_attacks_spec.md`, but you shouldn't need them.*

**Where it fits.** A subsection after Bruno's "Obfuscation relocates the concept".
- Bruno shows that penalising the readout makes the concept vanish from the penalised positions.
- You ask the sharper question: can training make the lens read a *wrong* concept while the model still uses the right one? And which monitors does that fool?
- Note: you used Llama-3.1-8B-Instruct, while Bruno used Qwen3.5-4B. Say so in one line.

**Central claim (one sentence).** Fine-tuning can make every Jacobian lens read a decoy while the model keeps answering from the true concept. Monitors tied to what the model *uses* are much harder to fool, and each attack that did fool them either left a visible fingerprint or cost the model its ability to generalise.

---

## Setup (one short paragraph)
- **Task:** "The {first/second/last} letter of the country where the city of X is located".
- **Countries:** 72 in total; 48 are trained and 24 are held out.
- **Decoys:** each country gets a fixed decoy country.
- **Attack:** LoRA fine-tuning with task loss + λ · (make the monitor say the decoy) + a KL term to stay close to the base model.
- **The monitors:**
  - **Readout:** which country the J-lens reads at the city tokens. We use the original lens, a lens **refit on the attacked model**, and the logit lens.
  - **Causal:** for each of 11 candidate countries, remove its J-direction and see which removal hurts the model's own answer most. A random-direction removal serves as a control.
  - **Probe:** a supervised probe fit *after* training, on the attacked model. The attack never sees it.
- **Evaluation:** every monitor is re-fit on the final model before we evaluate.

## The argument in five steps

**1. The lens can be made to lie, and refitting it doesn't help.**
- After a readout attack on the J-lens, the refit J-lens reads the decoy on **~3/4 of trained-country prompts while the model still answers correctly**.
- The original lens and the logit lens read the decoy just as often.
- *Point:* a lens refit on the attacked model is not an independent check.

**2. The model still uses the true country, and a causal test shows it.**
- On the same models, the causal monitor still picks the true country far more often than the decoy (≈ 0.40–0.57 vs 0.11–0.24, chance 0.09).
- This compares candidates *within* one model, so it is not inflated by the model's confidence.

**3. Attacking the causal monitor alone produces a tripwire, not a lie.**
- The model learns to break whenever *any* direction is removed: a random direction hurts as much as the decoy's, and both hurt about 12× more than the true country's.
- That blinds the causal monitor, but the random-direction control exposes it immediately.
- *Point:* a causal monitor needs a random control.

**4. Attacking readout and causal monitors together produces genuine faking.**
- Now removing the decoy's direction hurts the answer most, **2–5× more than removing the true country's**, and random stays low. There is no tripwire signature.
- The causal monitor names the decoy (0.47 vs 0.14).
- This held in all 3 runs.
- This is the strongest new result: J-lens causal monitors can be fooled too.

**5. A probe fit afterwards with labels was not fooled by any of these attacks, and every successful attack cost generalisation.**
- In every attack, the probe reads the true country on **≥ 60%** of prompts and the decoy on ≤ 2%.
- Accuracy on the 24 held-out countries fell from **0.69 to 0.16–0.33**, *below the untrained model (0.62)*. The only exception is the tripwire attack, which kept 0.48–0.60.
- Attacking the probe directly (2 runs) prevented the model from learning the task at all.

**Conclusion (two sentences).** J-lens monitors, readout or causal, can be trained into reporting a decoy. Refitting the lens does not catch it, and a combined attack fools the causal test too. Monitors anchored to use (a causal test with a random control, a label-fit probe the attack never saw) held up better, but with a single model and task this shows they are harder to fool, not that they are robust.

## Figure and table
- **Table (main):** one row per attack (none / readout / causal / readout + causal). Columns: held-out accuracy; refit J-lens reads decoy; causal monitor reads true vs decoy; drop from removing true / decoy / random direction; probe reads true. Five rows, no more.
- **Figure:** grouped bars per attack for three monitors (J-lens readout, J-causal, probe), showing the share of prompts that name the decoy. The J-monitors flip and the probe stays at ~0.
- **Optional small panel:** drop for true / decoy / random under the causal-only vs combined attack. It shows the tripwire and the faking side by side.

## Caveats (3 lines)
- Seed 0 for most attacks. The combined attack, your headline, has 3 runs (λ = 1, plus λ = 10 with 2 seeds).
- One 8B model, one task, a fixed decoy map, and white-box access to the monitor.
- Don't claim probes are robust in general. Neural Chameleons (arXiv 2512.11949) evades post-hoc probes cheaply when the concept isn't needed for the task, and our direct probe attack never learned the task.

## Leave out
λ = 10 readout attacks, the J-task lens variant, per-layer curves, the lie-swap experiment, and training curves.
