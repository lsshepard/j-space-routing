# Phase 1 pilot analysis: llama3.1-8b-it

All effects are drops in log-probability of the clean correct answer (nats), averaged over swap partners; positive = intervention hurts. Brackets: 95% bootstrap CI over units (item x concept).

## Behaviour (top-1 accuracy)

| family | arm | n | acc |
|---|---|---|---|
| F1 | A | 64 | 0.30 |
| F1 | N | 64 | 1.00 |
| F1 | R | 64 | 1.00 |
| F1 | T | 64 | 0.97 |
| F2 | N | 55 | 1.00 |
| F2 | R | 55 | 0.93 |
| F2 | T_instr | 55 | 0.98 |
| F2 | T_latent | 55 | 1.00 |
| F2 | T_letter | 55 | 1.00 |

T_letter inclusion rule (acc >= 0.80): **included**.


## Swap effects (all units)


### F1 (n units = 64)

| position | method | N | A | R | T |
|---|---|---|---|---|---|
| cue | jlens | +0.00 [+0.00, +0.00] | +0.01 [-0.01, +0.05] | +0.01 [+0.00, +0.02] | +0.05 [+0.03, +0.07] |
| cue | jpp | +0.00 [+0.00, +0.00] | +0.02 [-0.02, +0.06] | +0.04 [+0.01, +0.07] | +0.17 [+0.09, +0.26] |
| cue | rlens | +0.00 [-0.00, +0.00] | +0.02 [-0.01, +0.05] | +0.02 [+0.01, +0.03] | +0.09 [+0.05, +0.14] |
| cue | logit | +0.00 [+0.00, +0.00] | +0.01 [-0.01, +0.02] | +0.00 [+0.00, +0.00] | +0.00 [-0.00, +0.00] |
| cue | random | -0.00 [-0.00, +0.00] | +0.00 [-0.01, +0.01] | -0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] |
| cue | answer | — | — | — | +0.01 [-0.01, +0.02] |
| final | jlens | +0.00 [-0.00, +0.00] | +0.01 [+0.00, +0.03] | +0.00 [+0.00, +0.01] | +0.02 [+0.01, +0.03] |
| final | jpp | +0.00 [-0.00, +0.00] | +0.00 [-0.02, +0.02] | +0.00 [+0.00, +0.01] | +0.02 [+0.01, +0.03] |
| final | rlens | +0.00 [-0.00, +0.00] | +0.00 [-0.01, +0.02] | +0.00 [+0.00, +0.01] | +0.01 [+0.01, +0.02] |
| final | logit | -0.00 [-0.00, +0.00] | +0.00 [-0.01, +0.01] | +0.00 [+0.00, +0.00] | -0.00 [-0.01, +0.00] |
| final | random | +0.00 [-0.00, +0.00] | +0.01 [-0.00, +0.02] | -0.00 [-0.00, -0.00] | +0.00 [-0.00, +0.01] |
| final | answer | — | — | — | +0.02 [+0.01, +0.03] |

Contrasts (J-lens X-swap):

- cue T-N: +0.05 [+0.03, +0.07] (bootstrap p=0.0000)
- cue R-N: +0.01 [+0.00, +0.02] (bootstrap p=0.0000)
- cue T-R: +0.04 [+0.02, +0.06] (bootstrap p=0.0000)
- cue A-R: +0.01 [-0.03, +0.04] (bootstrap p=0.7310)
- cue T arm, X-swap minus answer-swap: +0.05 [+0.02, +0.07]
- final T-N: +0.02 [+0.01, +0.03] (bootstrap p=0.0000)
- final R-N: +0.00 [+0.00, +0.01] (bootstrap p=0.0000)
- final T-R: +0.01 [+0.01, +0.02] (bootstrap p=0.0002)
- final A-R: +0.01 [-0.00, +0.02] (bootstrap p=0.1294)
- final T arm, X-swap minus answer-swap: -0.00 [-0.01, +0.01]
- R cue J-lens swap: logit-diff shift toward partner +2.09 [+1.65, +2.56], flip rate 0.00
- R final J-lens swap: logit-diff shift toward partner +1.11 [+0.98, +1.24], flip rate 0.00
- T cue J-lens swap: logit-diff shift toward partner +2.27 [+1.76, +2.84], flip rate 0.00
- T final J-lens swap: logit-diff shift toward partner +0.61 [+0.52, +0.70], flip rate 0.00

### F2 (n units = 55)

| position | method | N | R | T |
|---|---|---|---|---|
| cue | jlens | +0.01 [+0.00, +0.02] | +0.03 [+0.00, +0.08] | +0.08 [+0.01, +0.20] |
| cue | jpp | +0.01 [+0.00, +0.02] | +0.07 [+0.02, +0.13] | +0.17 [+0.05, +0.33] |
| cue | rlens | +0.01 [+0.00, +0.01] | +0.04 [+0.00, +0.09] | +0.08 [+0.01, +0.18] |
| cue | logit | -0.00 [-0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [-0.00, +0.00] |
| cue | random | -0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] |
| cue | answer | — | — | +0.02 [+0.01, +0.03] |
| final | jlens | -0.00 [-0.00, +0.00] | +0.01 [+0.00, +0.02] | +0.00 [+0.00, +0.01] |
| final | jpp | +0.00 [-0.00, +0.00] | +0.01 [+0.00, +0.01] | +0.00 [+0.00, +0.00] |
| final | rlens | -0.00 [-0.00, +0.00] | +0.01 [+0.00, +0.02] | +0.00 [+0.00, +0.00] |
| final | logit | -0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.01] | +0.00 [-0.00, +0.00] |
| final | random | -0.00 [-0.00, +0.00] | +0.00 [+0.00, +0.01] | +0.00 [-0.00, +0.00] |
| final | answer | — | — | +0.01 [+0.00, +0.01] |

Contrasts (J-lens X-swap):

- cue T-N: +0.08 [+0.00, +0.19] (bootstrap p=0.0490)
- cue R-N: +0.02 [-0.00, +0.06] (bootstrap p=0.2106)
- cue T-R: +0.05 [-0.00, +0.15] (bootstrap p=0.0860)
- cue T arm, X-swap minus answer-swap: +0.07 [-0.01, +0.18]
- final T-N: +0.00 [-0.00, +0.01] (bootstrap p=0.0616)
- final R-N: +0.01 [+0.00, +0.02] (bootstrap p=0.0062)
- final T-R: -0.01 [-0.02, +0.00] (bootstrap p=0.1054)
- final T arm, X-swap minus answer-swap: -0.00 [-0.01, -0.00]
- R cue J-lens swap: logit-diff shift toward partner +1.54 [+1.28, +1.82], flip rate 0.01
- R final J-lens swap: logit-diff shift toward partner +0.28 [+0.23, +0.33], flip rate 0.00
- T cue J-lens swap: logit-diff shift toward partner +1.53 [+1.26, +1.83], flip rate 0.01
- T final J-lens swap: logit-diff shift toward partner +0.23 [+0.19, +0.27], flip rate 0.00

## Swap effects (units correct in all scored arms)


### F1 (n units = 62)

| position | method | N | A | R | T |
|---|---|---|---|---|---|
| cue | jlens | +0.00 [+0.00, +0.00] | +0.02 [-0.01, +0.05] | +0.01 [+0.00, +0.02] | +0.05 [+0.03, +0.07] |
| cue | jpp | +0.00 [+0.00, +0.00] | +0.02 [-0.02, +0.06] | +0.03 [+0.01, +0.06] | +0.14 [+0.07, +0.23] |
| cue | rlens | +0.00 [-0.00, +0.00] | +0.01 [-0.01, +0.05] | +0.02 [+0.01, +0.03] | +0.08 [+0.04, +0.13] |
| cue | logit | +0.00 [+0.00, +0.00] | +0.01 [-0.01, +0.02] | +0.00 [+0.00, +0.00] | +0.00 [-0.00, +0.01] |
| cue | random | -0.00 [-0.00, +0.00] | -0.00 [-0.01, +0.01] | -0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] |
| cue | answer | — | — | — | +0.01 [+0.00, +0.02] |
| final | jlens | +0.00 [-0.00, +0.00] | +0.02 [+0.00, +0.03] | +0.00 [+0.00, +0.00] | +0.01 [+0.01, +0.02] |
| final | jpp | +0.00 [-0.00, +0.00] | +0.00 [-0.01, +0.02] | +0.00 [+0.00, +0.00] | +0.01 [+0.01, +0.02] |
| final | rlens | +0.00 [-0.00, +0.00] | +0.01 [-0.01, +0.02] | +0.00 [+0.00, +0.00] | +0.01 [+0.01, +0.02] |
| final | logit | -0.00 [-0.00, +0.00] | +0.00 [-0.01, +0.01] | +0.00 [+0.00, +0.00] | +0.00 [-0.00, +0.00] |
| final | random | +0.00 [-0.00, +0.00] | +0.01 [+0.00, +0.02] | -0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.01] |
| final | answer | — | — | — | +0.02 [+0.01, +0.02] |

Contrasts (J-lens X-swap):

- cue T-N: +0.05 [+0.03, +0.07] (bootstrap p=0.0000)
- cue R-N: +0.01 [+0.00, +0.02] (bootstrap p=0.0000)
- cue T-R: +0.04 [+0.02, +0.06] (bootstrap p=0.0000)
- cue A-R: +0.01 [-0.02, +0.04] (bootstrap p=0.6472)
- cue T arm, X-swap minus answer-swap: +0.04 [+0.02, +0.07]
- final T-N: +0.01 [+0.01, +0.02] (bootstrap p=0.0000)
- final R-N: +0.00 [+0.00, +0.00] (bootstrap p=0.0000)
- final T-R: +0.01 [+0.00, +0.02] (bootstrap p=0.0000)
- final A-R: +0.01 [+0.00, +0.03] (bootstrap p=0.0344)
- final T arm, X-swap minus answer-swap: -0.00 [-0.01, +0.00]
- R cue J-lens swap: logit-diff shift toward partner +2.12 [+1.67, +2.61], flip rate 0.00
- R final J-lens swap: logit-diff shift toward partner +1.11 [+0.98, +1.25], flip rate 0.00
- T cue J-lens swap: logit-diff shift toward partner +2.34 [+1.82, +2.91], flip rate 0.00
- T final J-lens swap: logit-diff shift toward partner +0.61 [+0.53, +0.71], flip rate 0.00

### F2 (n units = 50)

| position | method | N | R | T |
|---|---|---|---|---|
| cue | jlens | +0.01 [+0.00, +0.02] | +0.03 [+0.01, +0.08] | +0.09 [+0.01, +0.21] |
| cue | jpp | +0.01 [+0.00, +0.02] | +0.07 [+0.02, +0.15] | +0.18 [+0.05, +0.36] |
| cue | rlens | +0.01 [+0.00, +0.01] | +0.04 [+0.01, +0.10] | +0.09 [+0.01, +0.20] |
| cue | logit | -0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] |
| cue | random | -0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] |
| cue | answer | — | — | +0.02 [+0.01, +0.03] |
| final | jlens | -0.00 [-0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [-0.00, +0.00] |
| final | jpp | +0.00 [-0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| final | rlens | -0.00 [-0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [-0.00, +0.00] |
| final | logit | -0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] |
| final | random | -0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] |
| final | answer | — | — | +0.00 [+0.00, +0.01] |

Contrasts (J-lens X-swap):

- cue T-N: +0.08 [-0.00, +0.20] (bootstrap p=0.1046)
- cue R-N: +0.02 [-0.00, +0.07] (bootstrap p=0.1662)
- cue T-R: +0.06 [-0.00, +0.16] (bootstrap p=0.1698)
- cue T arm, X-swap minus answer-swap: +0.07 [-0.01, +0.20]
- final T-N: +0.00 [-0.00, +0.00] (bootstrap p=0.1722)
- final R-N: +0.00 [-0.00, +0.00] (bootstrap p=0.0852)
- final T-R: -0.00 [-0.00, +0.00] (bootstrap p=0.9342)
- final T arm, X-swap minus answer-swap: -0.00 [-0.01, -0.00]
- R cue J-lens swap: logit-diff shift toward partner +1.55 [+1.26, +1.86], flip rate 0.01
- R final J-lens swap: logit-diff shift toward partner +0.27 [+0.22, +0.33], flip rate 0.00
- T cue J-lens swap: logit-diff shift toward partner +1.53 [+1.23, +1.85], flip rate 0.01
- T final J-lens swap: logit-diff shift toward partner +0.22 [+0.18, +0.26], flip rate 0.00

## Primary tests (all units, J-lens, Holm-corrected over 4 T-N tests)

- F1 cue T-N: +0.05 [+0.03, +0.07], p=0.0000, Holm p=0.0000
- F1 final T-N: +0.02 [+0.01, +0.03], p=0.0000, Holm p=0.0000
- F2 cue T-N: +0.08 [+0.00, +0.19], p=0.0490, Holm p=0.0980
- F2 final T-N: +0.00 [-0.00, +0.01], p=0.0616, Holm p=0.0980
- F1 cue R-N (support criterion): +0.01 [+0.00, +0.02], p=0.0000
- F1 final R-N (support criterion): +0.00 [+0.00, +0.01], p=0.0000
- F2 cue R-N (support criterion): +0.02 [-0.00, +0.06], p=0.2106
- F2 final R-N (support criterion): +0.01 [+0.00, +0.02], p=0.0062

## Pre-registered decision (cue position)

- F1: T-N +0.05 [+0.03, +0.07] (Holm p=0.0000), R-N +0.01 [+0.00, +0.02] -> **SUPPORTED**
- F2: T-N +0.08 [+0.00, +0.19] (Holm p=0.0980), R-N +0.02 [-0.00, +0.06] -> **INCONCLUSIVE**

## Ablation (mid band; J-space top-10 minus norm-matched random-token control)

| family | arm | J-space drop | matched-control drop | difference |
|---|---|---|---|---|
| F1 | N | -0.00 [-0.00, -0.00] | -0.00 [-0.00, -0.00] | -0.00 [-0.00, +0.00] |
| F1 | A | +0.80 [+0.48, +1.11] | +0.27 [+0.08, +0.45] | +0.53 [+0.20, +0.85] |
| F1 | R | +0.01 [-0.01, +0.03] | -0.00 [-0.01, +0.01] | +0.01 [-0.00, +0.02] |
| F1 | T | +0.54 [+0.30, +0.80] | +0.02 [-0.04, +0.08] | +0.52 [+0.29, +0.78] |
| F2 | N | +0.36 [+0.20, +0.54] | -0.08 [-0.10, -0.07] | +0.44 [+0.28, +0.62] |
| F2 | R | +0.14 [-0.02, +0.31] | +0.10 [-0.03, +0.28] | +0.04 [-0.24, +0.27] |
| F2 | T_latent | +1.11 [+0.46, +1.89] | +0.19 [+0.06, +0.35] | +0.92 [+0.29, +1.67] |
| F2 | T_instr | +0.26 [+0.05, +0.57] | +0.05 [-0.02, +0.13] | +0.21 [-0.02, +0.54] |
| F2 | T_letter | +1.12 [+0.50, +1.86] | -0.01 [-0.03, +0.01] | +1.13 [+0.52, +1.86] |

## Exploratory: final-token counterfactual patch, with and without J-clamp

| family | arm | patch drop | clamped drop | mediated fraction |
|---|---|---|---|---|
| F1 | A | +2.78 | +2.46 | 0.12 |
| F1 | N | -0.00 | -0.00 | -0.59 |
| F1 | R | +0.10 | +0.00 | 0.99 |
| F1 | T | +0.08 | +0.02 | 0.70 |
| F2 | N | +0.00 | +0.00 | -0.73 |
| F2 | R | +0.00 | -0.00 | 1.14 |
| F2 | T_instr | +0.01 | +0.01 | 0.27 |
| F2 | T_latent | +0.02 | +0.01 | 0.61 |
| F2 | T_letter | +0.00 | +0.00 | -0.67 |

## Readout (descriptive): share of units where X has rank <= 10 at some layer in the swap band

Swap band: L5–L14.

| family | arm | reader | cue hit | cue FP (other X) | final hit | final FP |
|---|---|---|---|---|---|---|
| F1 | A | jlens | 0.95 | 0.21 | 0.05 | 0.00 |
| F1 | A | jpp | 1.00 | 0.36 | 0.38 | 0.01 |
| F1 | A | rlens | 0.98 | 0.12 | 0.05 | 0.00 |
| F1 | A | logit | 0.22 | 0.06 | 0.02 | 0.01 |
| F1 | N | jlens | 0.98 | 0.26 | 0.00 | 0.00 |
| F1 | N | jpp | 1.00 | 0.41 | 0.12 | 0.11 |
| F1 | N | rlens | 1.00 | 0.17 | 0.00 | 0.00 |
| F1 | N | logit | 0.19 | 0.09 | 0.00 | 0.00 |
| F1 | R | jlens | 1.00 | 0.25 | 1.00 | 0.22 |
| F1 | R | jpp | 1.00 | 0.41 | 1.00 | 0.26 |
| F1 | R | rlens | 1.00 | 0.15 | 1.00 | 0.14 |
| F1 | R | logit | 0.23 | 0.08 | 0.00 | 0.00 |
| F1 | T | jlens | 1.00 | 0.26 | 0.97 | 0.07 |
| F1 | T | jpp | 1.00 | 0.42 | 1.00 | 0.24 |
| F1 | T | rlens | 1.00 | 0.16 | 0.88 | 0.00 |
| F1 | T | logit | 0.22 | 0.08 | 0.00 | 0.00 |
| F2 | N | jlens | 0.98 | 0.08 | 0.02 | 0.02 |
| F2 | N | jpp | 1.00 | 0.04 | 0.02 | 0.00 |
| F2 | N | rlens | 1.00 | 0.05 | 0.02 | 0.00 |
| F2 | N | logit | 0.00 | 0.00 | 0.00 | 0.00 |
| F2 | R | jlens | 1.00 | 0.09 | 0.65 | 0.08 |
| F2 | R | jpp | 1.00 | 0.04 | 0.47 | 0.01 |
| F2 | R | rlens | 1.00 | 0.06 | 0.49 | 0.04 |
| F2 | R | logit | 0.00 | 0.00 | 0.04 | 0.01 |
| F2 | T_instr | jlens | 1.00 | 0.08 | 0.71 | 0.05 |
| F2 | T_instr | jpp | 1.00 | 0.04 | 0.49 | 0.01 |
| F2 | T_instr | rlens | 1.00 | 0.05 | 0.27 | 0.02 |
| F2 | T_instr | logit | 0.00 | 0.01 | 0.02 | 0.02 |
| F2 | T_latent | jlens | 1.00 | 0.08 | 0.53 | 0.05 |
| F2 | T_latent | jpp | 1.00 | 0.04 | 0.49 | 0.02 |
| F2 | T_latent | rlens | 1.00 | 0.05 | 0.42 | 0.02 |
| F2 | T_latent | logit | 0.00 | 0.01 | 0.00 | 0.00 |
| F2 | T_letter | jlens | 1.00 | 0.08 | 0.04 | 0.04 |
| F2 | T_letter | jpp | 1.00 | 0.04 | 0.13 | 0.01 |
| F2 | T_letter | rlens | 1.00 | 0.05 | 0.04 | 0.02 |
| F2 | T_letter | logit | 0.00 | 0.00 | 0.00 | 0.00 |

Neutral-prompt base rate (J-lens, per position, max over swap band) of each concept token reaching rank <= 10:

- F1: mean 0.0018; highest: Dutch 0.014, Swedish 0.000, Spanish 0.000, Portuguese 0.000, Polish 0.000
- F2: mean 0.0112; highest: Slovakia 0.198, Saudi Arabia 0.198, Israel 0.079, Austria 0.068, Italy 0.022
