# §3 Does post-training move computation out of J-space?

**Question.** Fine-tuning might teach a model to do a task without the concept directions a J-lens monitor reads. If so, monitors would go blind exactly where training pressure is highest. We test this on Llama-3.1-8B-Instruct.

**Instrument.** We take the country's J-lens directions at the city or capital tokens. Then we either swap them for another country's or ablate them. We measure how much the answer moves, always against a random direction of the same size.

## The argument in four steps

**1. Practice on a skill the model already has does not reduce reliance.**
- *Task:* "first letter of the country whose capital is X".
- *Training:* LoRA SFT with repeated or varied practice, 12 seeds. We pre-registered that repeated practice would shrink the swap effect.
- *Result:* the swap effect's share of the model's decision margin was **0.40 before and 0.40 after** practice.
- *Raw logits look like the opposite:* the effect rose, repeated − varied +2.69 logits, p = 0.03. But the model's confidence rose just as much, so this is not more reliance.
- *Factorial follow-up:* separating repetition from variety is null.

**2. Learning a new skill routes it through J-space.**
- *Task:* "second letter of the country where (non-capital) city X is". The base model gets this right only ~30% of the time.
- *Learning:* after SFT, accuracy on held-out cities of trained countries was **0.85, vs 0.32 for untrained countries**, so the model learned it at the country level.
- *How we test reliance:* we erase the country's J-directions at the city tokens, in layers 5–14 at once, and see how much the answer suffers.
  - The score is the correct letter's logit minus the average of the other 25 letters.
  - We report the drop in that score, minus the drop from erasing a random subspace of the same size.
- *Reliance:* after SFT, erasing the country costs **3.35 logits**; in the base model it costs 0.79.
  - In accuracy terms, it pulls the trained model from 0.89 down to 0.71 (base: 0.32 → 0.26).
  - The model now needs the J-directions to do the new skill.
- *RL (GRPO):* gives the same result, **3.21 logits** (accuracy 0.98 → 0.89).

**3. The test would have caught a bypass (positive control).**
- *Setup:* we trained the same skill while scrambling the country's J-component at every training step. This forces the model to learn without it.
- *Accuracy:* the model learns just as well (1.00 trained / 0.82 held-out cities).
- *Reliance:* erasing the country now costs only **0.36 logits**, and accuracy barely moves (0.91 → 0.90).
  - Its accuracy matches the SFT model's, so the 3.35 vs 0.36 gap is not a confidence effect.
- *What it shows:* post-training *can* move computation out of J-space, and our measure sees it when it happens. So steps 1–2 are real negatives, not an insensitive instrument.

**4. Where it does happen, a readout monitor can't see it.**
- *Readout:* on the bypass models, the J-lens readout still finds the country as often as on normal models (**0.75 vs 0.69** flagged).
- *Causal test:* removing the country's direction separates them (**0.18 vs 0.90** logit drop).
- *Caveat:* as a per-item alarm, the causal test is weak (it flags 14–21% of items).

**Conclusion.** Here, post-training kept the computation in J-space: practice left the reliance unchanged, and a new skill came to depend on it. Training can route around J-space when forced to. If that ever happens naturally, the readout monitor would miss it and a causal test would catch it on average. That makes §3 a bridge to §4, where the bypass is produced on purpose.

**Scope.** One 8B model, LoRA, entity concepts (countries), and short training (≤1000 steps).

## Figure and table
- **Fig. 3 (the one figure):** J-ablation cost for base, SFT, RL and scrambled models (bars), with the readout flag rate as dots on a second axis. Causal reliance moves a lot while readout stays flat, so the figure carries steps 2–4.
- **Box:** "Raw causal effects grow with confidence". One line with the 0.40 → 0.40 normalisation.

All numbers are verified against `p3-p4@833ff66`. CIs, seeds and caveats for the appendix are in `section3_training_details.md`.
