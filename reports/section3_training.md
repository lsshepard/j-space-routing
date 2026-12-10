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

**2. Learning a new skill does not move it out of J-space either.**
- *Task:* "second letter of the country where (non-capital) city X is". The base model gets this right only ~30% of the time.
- *Learning:* after SFT, accuracy on held-out cities of trained countries was **0.85, vs 0.32 for untrained countries**. So the model learned it at the country level.
- *How we test reliance:* we erase the country's J-directions at the city tokens, in layers 5–14 at once.
  - We measure what **share of the correct answer's score** (its logit minus the average of the other 25 letters) disappears, beyond erasing a random subspace of the same size.
- *Result:* erasing the country removes **about 20% of the score in the base model and about 18% after SFT** (13% after RL).
  - In raw logits the cost looks 4× larger (0.79 → 3.35). But the score itself grew 4× as the model became confident (4.1 → 16.7), the same trap as in step 1.
  - So the new skill uses J-space in the same proportion as the base model's attempt did. Reliance is unchanged, not increased.

**3. The test would have caught a bypass (positive control).**
- *Setup:* we trained the same skill while scrambling the country's J-component at every training step. This forces the model to learn without it.
- *Accuracy:* the model learns just as well (1.00 trained / 0.82 held-out cities).
- *Reliance:* erasing the country now removes only **2% of the score** (vs 18% for SFT at the same accuracy), and accuracy barely moves (0.91 → 0.90 vs 0.89 → 0.71).
- *What it shows:* post-training *can* move computation out of J-space, and our measure sees it when it happens. So steps 1–2 are real negatives, not an insensitive instrument.

**4. Where it does happen, a readout monitor can't see it.**
- *Readout:* on the bypass models, the J-lens readout still finds the country as often as on normal models (**0.75 vs 0.69** flagged).
- *Causal test:* removing the country's direction separates them (**0.18 vs 0.90** logit drop).
- *Caveat:* as a per-item alarm, the causal test is weak (it flags 14–21% of items).

**Conclusion.** Here, post-training did not reduce reliance on J-space. Practice left it unchanged, and a newly learned skill relied on it in the same proportion as the base model. Training can route around J-space when forced to. If that ever happens naturally, the readout monitor would miss it and a causal test would catch it on average. That makes §3 a bridge to §4, where the bypass is produced on purpose.

**Scope.** One 8B model, LoRA, entity concepts (countries), and short training (≤1000 steps).

## Figure and table
- **Fig. 3 (the one figure):** share of the answer removed by J-ablation for base (20%), SFT (18%), RL (13%) and scrambled (2%) models (bars), with the readout flag rate as dots on a second axis. Causal reliance collapses only for the scrambled model while readout stays flat, so the figure carries steps 2–4.
- **Box:** "Raw causal effects grow with confidence". Both studies show it: practice gives raw +2.69 but a 0.40 → 0.40 share; the new skill gives raw 0.79 → 3.35 but a 20% → 18% share.

All numbers are verified against `p3-p4@833ff66`. CIs, seeds and caveats for the appendix are in `section3_training_details.md`.
