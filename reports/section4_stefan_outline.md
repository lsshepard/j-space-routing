# 4.x Can a model make the J-lens lie? (outline, structured like §3)

**Placement:** a new subsection after "Obfuscation relocates the concept".

## Opening (question)
- Bruno's penalty makes the concept *disappear* from the lens. A worse failure for a monitor is a lens that shows a *wrong* concept while the model uses the right one.
- Question: can fine-tuning make the J-lens read a decoy, and which monitors does it fool?
- Note in one line: we used Llama-3.1-8B-Instruct, while Bruno used Qwen3.5-4B.

## Design
- **Task:** "the {first/second/last} letter of the country where city X is". 48 countries are trained and 24 are held out. Each country gets a fixed decoy country.
- **Attack:** LoRA fine-tuning that rewards the correct answer plus a term that rewards a chosen monitor for naming the decoy.
- **Three attacks:**
  - against the **readout** monitor;
  - against the **causal** monitor;
  - against **both** at once.
- **Binding experiment:** a separate run where we first forced the answer to go *only* through the country's J-directions, then penalised the lenses.

## Measuring
- **Readout monitor:** which country the J-lens shows at the city tokens. We check the original lens, a lens refit on the trained model, and the logit lens.
- **Causal monitor:** remove each of 11 candidate countries' J-directions in turn. The one whose removal hurts the answer most is the monitor's reading, and a random direction is the control.
  - The comparison is between candidates within one model, so the model's confidence doesn't inflate it.
- **Held-out monitors:** monitors that were never part of any attack, all fit on the final model.
  - Two more lenses built from the model's weights: J++ and the R-lens.
  - Six directions fitted to labelled data: probes on the J-span, at other layers, at the cue and at the last token, plus two difference-of-means directions.
- Every monitor is refit on the final model before evaluation.

## Results
- **Readout attacks make the whole lens family lie, and refitting doesn't help.** The refit J-lens shows the decoy on ~3/4 of trained-country prompts (3 seeds). Accuracy on those prompts barely drops: 0.88–0.97, against 1.00 with no attack. The cost shows up on the 24 held-out countries: 0.14–0.40, against ~0.65 with no attack and 0.62 for the untrained model. J++, the R-lens and the logit lens show it too: every lens built from the model's own weights.
- **The model still uses the true country.** On the readout-attacked models, removing the true country's J-direction still cuts the probability of the model's answer to about 40–50% of its value (log-prob drop 0.70–0.97). Removing the decoy's direction leaves 70–90% (drop 0.08–0.34), and a random direction leaves ~95%. Per prompt, the causal monitor names the true country about 0.5 of the time and the decoy about 0.2 (chance 0.09). With no attack, removing the true direction leaves ~23% (drop 1.48), so the dependence is weaker after the attack but still points at the real country.
- **Attacking the causal monitor alone makes the model fragile, not deceptive.** The attack rewards the model for surviving removal of the true direction and for failing when the decoy's direction is removed. The model's cheapest way to do that is to fail when *any* country direction is removed. Removing the decoy leaves ~2% of the answer's probability, but removing a random country's direction leaves ~3%, while removing the true one leaves ~73%. The causal monitor is blinded (it names the true country on only 3–6% of prompts), but it does not point at the decoy specifically. Comparing against a random direction exposes this at once. Nothing else changes: the lens still shows the true country (0.94–1.00), the probe-based causal check still finds it, and accuracy stays at 0.98–0.99 on trained countries and 0.48–0.60 on held-out ones. That makes this the cheapest attack, and the easiest to catch.
- **Attacking both fools both J-lens monitors.** The decoy's direction becomes the one the answer depends on most (2–5× the true country's), with no fragility signature. This held in all 3 runs.
- **Directions fitted to data were not fooled.**
  - Across every lens, causal and combined attack (18 models), all six data-fitted monitors named the decoy on ≤ 3% of prompts.
  - The best of them still read the true country on 60–96%.
- **Every attack that fooled a monitor cost generality.** Held-out-country accuracy fell from ~0.65 (no attack) to 0.14–0.40, below the untrained model (0.62).
- **Attacking a probe directly doesn't work.** We tried 11 runs, including weak penalties (λ 0.03–1) and probe plus lens together.
  - No setting kept the task: accuracy was at most 0.58 vs 0.90, and held-out countries ≤ 0.27.
  - The attacked probe was partly fooled (decoy 0.05–0.17). A freshly fitted probe was not (true ~0.5, decoy ≤ 0.02).
  - The lenses collapsed to one constant country: blinded, not lying.
- **Used but not readable (binding).**
  - After binding, removing the country's J-directions drops accuracy to 4% (normal SFT: ~65%).
  - Penalising the lenses then cut J-lens recall from ~0.96 to 0.29–0.56, even though the answer still depended on those directions (accuracy 3% without them).
  - J++, which was left out of this penalty, still read it at 0.82–0.90. This is a suppression penalty, though, not a decoy attack: under decoy attacks J++ is fooled along with the J-lens, so a held-out lens is not a reliable check.

## Takeaway
- J-lens monitors, readout and causal, can be trained to show a fake or hidden concept, and refitting the lens doesn't catch it.
- The dividing line is how a monitor is built. Attacks fool every lens derived from the model's weights, because they rewrite the representation those lenses read. Directions fitted to labelled data were not fooled by any lens, causal or combined attack, and a causal test with a random control catches the cheap attack. Fooling the use-anchored monitors either left a signature or cost the model generality.
- Caveats: one model and task; 1–3 seeds per attack (3 for the main lens attacks and the combined attack); white-box attacker. On the damaged probe-attack models, the causal monitor with probe directions drops to chance. "Held up better" is not "robust": Neural Chameleons shows probes can be evaded when the task doesn't need the concept.

## Figure and table
- **Table:** one row per attack (none / readout / causal / both). Columns: held-out accuracy; lens shows decoy; causal monitor true vs decoy; removal drop for true / decoy / random; probe reads true.
- **Figure:** for each attack, the share of prompts where each monitor names the decoy. Lenses from the weights (J, J++, R, logit) sit high; data-fitted directions sit at ~0. This is the key figure.
