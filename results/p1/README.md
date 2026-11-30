# Phase 1 pilot: results

**Pre-registration:** `docs/phase1_preregistration.md`, frozen at commit `a25f018`.

**Full analyser output** (`jspace/analyze_p1.py`, unchanged since the freeze):
- Llama: `llama3.1-8b-it_report.md`
- Qwen: `qwen3.5-4b_report.md`

**Raw records:** one JSON line per prompt, in `<model>.jsonl`. The neutral-prompt base rates are in `<model>_neutral.json`.

**Units:** effects are drops in log-probability of the clean correct answer, in nats. Positive means the intervention hurts the answer. Intervals are 95% paired bootstrap CIs over units.

## 1. Pre-registered verdicts (Llama-3.1-8B-Instruct, J-lens X-swap at the cue tokens)

| Family | T − N | R − N | Holm p (T − N) | Verdict |
|---|---|---|---|---|
| F1: language of a passage | +0.05 [+0.03, +0.07] | +0.01 [+0.00, +0.02] | < 0.0001 | **SUPPORTED** |
| F2: capital → country | +0.08 [+0.00, +0.19] | +0.02 [−0.00, +0.06] | 0.098 | **INCONCLUSIVE** |

**Pre-registered secondary checks:**

| Check | Result | Prediction met? |
|---|---|---|
| F1 A − R | +0.01 [−0.03, +0.04] | No. The prediction was A < R. |
| X-swap minus answer-swap in T arms, at the cue: F1 | +0.05 [+0.02, +0.07] | Yes (> 0) |
| X-swap minus answer-swap in T arms, at the cue: F2 | +0.07 [−0.01, +0.18] | Not significant |
| Ablation ordering N ≈ A < R, T | — | No; see §3 |

**Go / no-go rule:** formally a **Go**. F1 is SUPPORTED, and the answer-swap control behaves interpretably: in T arms at the cue, the X-swap beats the answer-swap.

**But the decision should not rest on this.** The effects are about 0.05 nats, while Phase 0 swaps flipped 41% of answers. The next section explains why the measure is close to insensitive.

## 2. Why the swap effects are so small (diagnosis, not pre-registered)

1. **The answers are at ceiling.** With two-shot prompts, Llama is near-certain in most scored arms. Median clean log-prob by arm:

   | Family | N | R | T | A |
   |---|---|---|---|---|
   | F1 | −0.001 | −0.003 | −0.13 | −3.1 |
   | F2 | −0.10 | −0.02 | −0.03 to −0.04 | — |

   The J-lens swap does move the logits. In R and T arms the logit difference shifts towards the partner's answer by **+1.5 to +2.3 logits** (CIs well above 0). The correct answer still wins almost every time: the flip rate is ≤ 0.01. Log-prob drop is therefore close to blind in exactly the arms where we want to measure.

2. **Baseline confidence differs between arms, which confounds T − N.** F1's T arm is the least confident scored arm, so it has the most room for a drop. Part of F1's "SUPPORTED" T − N contrast may be headroom, not routing.

3. **The cause is not the band-wide swap cancelling itself.** We checked this. On Qwen3.5-0.8B (CPU), a swap over the whole band and a single-layer swap give similar effects (2–9 nats on two-hop prompts). Why Llama's band swap rarely flips the answer when Phase 0's best single-layer swap did is still open. The likely culprits are the near-ceiling prompts and differences in the few-shot prefix, but we have not tested them.

## 3. Ablation (top-10 J-directions minus the norm-matched control, mid band L11–20)

| Family | Arm | J-space minus control |
|---|---|---|
| F1 | N | −0.00 [−0.00, +0.00] |
| F1 | A | **+0.53 [+0.20, +0.85]** |
| F1 | R | +0.01 [−0.00, +0.02] |
| F1 | T | **+0.52 [+0.29, +0.78]** |
| F2 | N | **+0.44 [+0.28, +0.62]** |
| F2 | R | +0.04 [−0.24, +0.27] |
| F2 | T_latent | **+0.92 [+0.29, +1.67]** |
| F2 | T_instr | +0.21 [−0.02, +0.54] |
| F2 | T_letter | **+1.13 [+0.52, +1.86]** |

The controls work: both conditions remove the same 1.0% of residual energy per position. What the results show:

- **Transform arms are hurt more than report arms, in both families.** This fits H.
- **The predicted N ≈ A < R ordering fails:**
  - **R is ablation-proof.** But R answers sit at ceiling (see §2), and "X is the answer" means the answer's own token is spared from the ablation.
  - **A is hurt.** Next-word prediction in a foreign language depends on the top J-directions. Its baseline is low (log-prob −3.1), so this is a different regime.
  - **F2's N arm is hurt.** Copying "Lima" probably needs the J-directions at the cue token itself. That makes it a poor "not needed" arm for an ablation that acts on every position.

## 4. Exploratory clamp, and readout

**Final-token counterfactual patch (Llama):**
- The patch barely moves R and T answers (≤ 0.1 nats), again because of the ceiling, so the "mediated fraction" (0.6–1.0) is computed from tiny numbers. Not interpretable.
- In the F1 A arm the patch has a large effect (2.8 nats), but only 12% of it runs through the J-span.

**Readout:** X reaches top-10 at the cue in almost every arm under all three Jacobian lenses, including N, with false-positive rates of 5–40%. This replicates Phase 0: **readout presence does not distinguish arms**. At the final token, X appears in R and T arms (0.5–1.0) but rarely in N and A (≤ 0.05). That is descriptive evidence of a task-dependent J-space presence at the read-out position.

## 5. Qwen3.5-4B (replication; does not count towards the decision)

Qwen is much less saturated than Llama, and it shows the predicted pattern clearly. Run with the identical pre-registered analysis, the J-lens X-swap at the cue gives **SUPPORTED for both families**.

**Effects by arm** (log-prob drop in nats; 95% CI):

| Family | Units | N | A | R | T | Answer-swap (T) |
|---|---|---|---|---|---|---|
| F1 | 64 (all) | +0.01 [−0.00, +0.03] | +0.76 [+0.35, +1.25] | +0.95 [+0.56, +1.41] | **+1.37 [+0.93, +1.88]** | +0.20 [+0.12, +0.31] |
| F1 | 17 (correct in N, R, T) | +0.01 | +0.03 | +0.61 | **+1.09** | +0.19 |
| F2 | 55 (all) | +0.45 [+0.28, +0.63] | — | +0.92 [+0.54, +1.35] | **+1.41 [+0.86, +2.01]** | +0.83 [+0.39, +1.37] |
| F2 | 49 (correct) | +0.46 | — | +0.93 | **+1.50** | +0.87 |

**Contrasts** (all units, cue position):

| Contrast | F1 | F2 |
|---|---|---|
| T − N | +1.36 [+0.92, +1.86], Holm p < 0.001 | +0.96 [+0.52, +1.48], Holm p < 0.001 |
| R − N | +0.94 [+0.55, +1.40] | +0.47 [+0.20, +0.79] |
| T − R | +0.42 [+0.21, +0.62] | +0.49 [+0.15, +0.86] |
| X-swap minus answer-swap (T arm) | +1.17 [+0.76, +1.63] | +0.61 [+0.23, +1.00] |
| A − R | −0.19 [−0.42, +0.01] | — |

In the correct-only F1 subset, A − R is −0.57 [−0.91, −0.26], which meets the A < R prediction.

**What this shows:**
- **The ordering N ≈ A < R < T holds** (A ≈ N in the correct-only subset), and it holds for both families.
- **The controls stay at zero:** logit-lens and random-direction swaps.
- **The X-swap clearly beats the answer-swap.** That argues against "the cue already encodes the answer" as a full explanation.
- **J-lens is the strongest swap direction on Qwen.** R-lens comes second and J++ is weaker. This is the reverse of Phase 0's two-hop ranking, so lens choice matters.
- **Final-token swaps do nothing in either model.** The routing happens at the cue, not at the read-out position.

**Confidence check:**
- **F2 is the clean case.** R and T arms are equally confident (median clean log-prob −0.03 and −0.07), yet T is hurt more. N is *less* confident (−0.39) but hurt *less*, so headroom cannot explain the ordering.
- **F1's T arm is the weak spot.** Qwen mostly fails the endonym task: accuracy 0.27, median log-prob −1.7. The all-units F1 T effect is therefore partly headroom. The correct-only subset (n = 17) keeps the same ordering.

**Other measures:**
- **T_letter** is excluded by the pre-registered rule (accuracy 0.13).
- **Ablation:**
  - F2 fits H: R, T_latent and T_instr ≈ +1.0 to +1.2 net of the control, against N at +0.56.
  - F1 is uninformative: N comes out negative, and T is dominated by the control (both remove about 5 nats).
- **The exploratory clamp** is uninterpretable again: the patch drops are about 0.

**Overall: model disagreement.** Qwen supports H strongly. Llama shows the same *direction*, but the effect is roughly 20–30× smaller, and we attribute most of that to ceiling saturation (§2). Phase 0 already flagged Qwen as leaky under ablation, so neither model alone is the full answer.

## 6. Recommendation for Phase 2

On Qwen, the measure works and shows the predicted N ≈ A < R < T pattern. On Llama, the main pre-registered model, it is nearly blind. Before scaling to 8–10 families, fix the sensitivity, so that Llama can confirm or refute the Qwen pattern. This is a cheap Phase 1b on the same stimuli, about $1–2:

1. **Score swaps with a metric that has headroom.**
   - Primary: the logit-difference shift towards the partner, defined for **every** arm, including N (for N, use the partner's would-be answer token).
   - Secondary: the flip rate.
   - Report the log-prob drop only alongside clean confidence.
2. **Lower the ceiling.** Use zero-shot or one-shot prompts, or match confidence across arms by stratifying on clean log-prob.
3. **Swap at single layers across the band,** as in Phase 0, and pre-register the summary (mean and max over layers). That separates "the band swap is weak" from "this arm doesn't route".
4. **Redefine F2's N arm** so the ablation can't hurt it by destroying the cue token itself. For example, the capital appears in the prompt but the task is about an unrelated earlier word.
