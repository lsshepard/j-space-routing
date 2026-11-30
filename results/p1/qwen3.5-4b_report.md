# Phase 1 pilot analysis: qwen3.5-4b

All effects are drops in log-probability of the clean correct answer (nats), averaged over swap partners; positive = intervention hurts. Brackets: 95% bootstrap CI over units (item x concept).

## Behaviour (top-1 accuracy)

| family | arm | n | acc |
|---|---|---|---|
| F1 | A | 64 | 0.27 |
| F1 | N | 64 | 1.00 |
| F1 | R | 64 | 1.00 |
| F1 | T | 64 | 0.27 |
| F2 | N | 55 | 0.98 |
| F2 | R | 55 | 0.93 |
| F2 | T_instr | 55 | 0.96 |
| F2 | T_latent | 55 | 0.98 |
| F2 | T_letter | 55 | 0.13 |

T_letter inclusion rule (acc >= 0.80): **excluded**.


## Swap effects (all units)


### F1 (n units = 64)

| position | method | N | A | R | T |
|---|---|---|---|---|---|
| cue | jlens | +0.01 [-0.00, +0.03] | +0.76 [+0.35, +1.25] | +0.95 [+0.56, +1.41] | +1.37 [+0.93, +1.88] |
| cue | jpp | +0.01 [-0.00, +0.02] | +0.04 [-0.01, +0.09] | +0.21 [+0.09, +0.37] | +0.67 [+0.43, +0.94] |
| cue | rlens | +0.01 [-0.00, +0.02] | +0.26 [+0.08, +0.49] | +0.57 [+0.32, +0.86] | +1.15 [+0.78, +1.56] |
| cue | logit | +0.00 [+0.00, +0.01] | -0.00 [-0.01, +0.01] | +0.00 [+0.00, +0.01] | +0.01 [-0.01, +0.03] |
| cue | random | +0.00 [-0.00, +0.01] | +0.00 [-0.02, +0.03] | +0.00 [-0.00, +0.00] | -0.00 [-0.02, +0.02] |
| cue | answer | — | — | — | +0.20 [+0.12, +0.31] |
| final | jlens | +0.00 [-0.00, +0.00] | +0.05 [-0.00, +0.14] | +0.00 [-0.00, +0.00] | +0.00 [-0.01, +0.01] |
| final | jpp | +0.00 [-0.00, +0.00] | +0.00 [-0.01, +0.02] | +0.00 [-0.00, +0.00] | -0.00 [-0.01, +0.01] |
| final | rlens | -0.00 [-0.00, +0.00] | +0.01 [-0.01, +0.02] | +0.00 [-0.00, +0.00] | +0.01 [-0.00, +0.02] |
| final | logit | +0.00 [-0.00, +0.00] | -0.00 [-0.01, +0.01] | +0.00 [-0.00, +0.00] | -0.01 [-0.02, +0.00] |
| final | random | +0.00 [-0.00, +0.00] | -0.01 [-0.02, +0.01] | +0.00 [-0.00, +0.00] | -0.00 [-0.02, +0.01] |
| final | answer | — | — | — | -0.01 [-0.03, +0.01] |

Contrasts (J-lens X-swap):

- cue T-N: +1.36 [+0.92, +1.86] (bootstrap p=0.0000)
- cue R-N: +0.94 [+0.55, +1.40] (bootstrap p=0.0000)
- cue T-R: +0.42 [+0.21, +0.62] (bootstrap p=0.0000)
- cue A-R: -0.19 [-0.42, +0.01] (bootstrap p=0.0660)
- cue T arm, X-swap minus answer-swap: +1.17 [+0.76, +1.63]
- final T-N: -0.00 [-0.01, +0.01] (bootstrap p=0.9842)
- final R-N: -0.00 [-0.00, +0.00] (bootstrap p=0.8654)
- final T-R: +0.00 [-0.01, +0.01] (bootstrap p=0.9754)
- final A-R: +0.05 [-0.00, +0.14] (bootstrap p=0.0618)
- final T arm, X-swap minus answer-swap: +0.01 [-0.01, +0.03]
- R cue J-lens swap: logit-diff shift toward partner +6.12 [+5.28, +6.98], flip rate 0.26
- R final J-lens swap: logit-diff shift toward partner +0.01 [-0.01, +0.03], flip rate 0.00
- T cue J-lens swap: logit-diff shift toward partner +5.19 [+4.41, +6.00], flip rate 0.09
- T final J-lens swap: logit-diff shift toward partner +0.01 [-0.01, +0.03], flip rate 0.00

### F2 (n units = 55)

| position | method | N | R | T |
|---|---|---|---|---|
| cue | jlens | +0.45 [+0.28, +0.63] | +0.92 [+0.54, +1.35] | +1.41 [+0.86, +2.01] |
| cue | jpp | +0.17 [+0.09, +0.27] | +0.25 [+0.09, +0.46] | +0.36 [+0.15, +0.62] |
| cue | rlens | +0.31 [+0.17, +0.46] | +0.67 [+0.36, +1.03] | +0.84 [+0.47, +1.26] |
| cue | logit | -0.00 [-0.01, +0.00] | +0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] |
| cue | random | +0.00 [-0.00, +0.01] | -0.00 [-0.00, +0.00] | -0.00 [-0.01, +0.00] |
| cue | answer | — | — | +0.83 [+0.39, +1.37] |
| final | jlens | -0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.01] | -0.00 [-0.00, +0.00] |
| final | jpp | +0.00 [-0.00, +0.01] | +0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] |
| final | rlens | -0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] |
| final | logit | +0.00 [-0.00, +0.01] | -0.00 [-0.01, +0.00] | -0.00 [-0.00, +0.00] |
| final | random | +0.00 [-0.00, +0.01] | +0.00 [-0.00, +0.01] | +0.00 [-0.00, +0.00] |
| final | answer | — | — | +0.00 [-0.00, +0.00] |

Contrasts (J-lens X-swap):

- cue T-N: +0.96 [+0.52, +1.48] (bootstrap p=0.0000)
- cue R-N: +0.47 [+0.20, +0.79] (bootstrap p=0.0000)
- cue T-R: +0.49 [+0.15, +0.86] (bootstrap p=0.0028)
- cue T arm, X-swap minus answer-swap: +0.61 [+0.23, +1.00]
- final T-N: -0.00 [-0.00, +0.00] (bootstrap p=0.9146)
- final R-N: +0.00 [-0.00, +0.01] (bootstrap p=0.2312)
- final T-R: -0.00 [-0.01, -0.00] (bootstrap p=0.0458)
- final T arm, X-swap minus answer-swap: -0.00 [-0.00, -0.00]
- R cue J-lens swap: logit-diff shift toward partner +7.06 [+5.81, +8.37], flip rate 0.16
- R final J-lens swap: logit-diff shift toward partner +0.03 [+0.01, +0.06], flip rate 0.00
- T cue J-lens swap: logit-diff shift toward partner +7.43 [+6.05, +8.89], flip rate 0.16
- T final J-lens swap: logit-diff shift toward partner +0.03 [+0.01, +0.05], flip rate 0.00

## Swap effects (units correct in all scored arms)


### F1 (n units = 17)

| position | method | N | A | R | T |
|---|---|---|---|---|---|
| cue | jlens | +0.01 [-0.00, +0.02] | +0.03 [-0.09, +0.15] | +0.61 [+0.35, +0.90] | +1.09 [+0.79, +1.42] |
| cue | jpp | +0.00 [-0.00, +0.01] | +0.01 [-0.03, +0.06] | +0.04 [+0.02, +0.06] | +0.57 [+0.22, +0.98] |
| cue | rlens | +0.00 [-0.00, +0.01] | -0.04 [-0.16, +0.05] | +0.42 [+0.18, +0.71] | +1.07 [+0.63, +1.56] |
| cue | logit | -0.00 [-0.00, +0.00] | -0.00 [-0.02, +0.02] | -0.00 [-0.00, +0.00] | +0.03 [+0.00, +0.07] |
| cue | random | -0.00 [-0.00, +0.00] | +0.00 [-0.03, +0.03] | +0.00 [-0.00, +0.00] | +0.02 [+0.00, +0.04] |
| cue | answer | — | — | — | +0.19 [+0.09, +0.34] |
| final | jlens | -0.00 [-0.00, +0.00] | -0.02 [-0.05, +0.01] | +0.00 [-0.00, +0.00] | +0.00 [-0.01, +0.02] |
| final | jpp | +0.00 [-0.00, +0.00] | -0.01 [-0.04, +0.01] | +0.00 [-0.00, +0.00] | +0.00 [-0.01, +0.01] |
| final | rlens | -0.00 [-0.00, +0.00] | -0.01 [-0.05, +0.02] | +0.00 [-0.00, +0.00] | +0.00 [-0.01, +0.01] |
| final | logit | -0.00 [-0.00, +0.00] | -0.00 [-0.02, +0.01] | +0.00 [-0.00, +0.00] | -0.00 [-0.02, +0.01] |
| final | random | +0.00 [-0.00, +0.00] | +0.01 [-0.01, +0.03] | +0.00 [-0.00, +0.00] | +0.00 [-0.02, +0.03] |
| final | answer | — | — | — | +0.01 [-0.00, +0.03] |

Contrasts (J-lens X-swap):

- cue T-N: +1.08 [+0.78, +1.41] (bootstrap p=0.0000)
- cue R-N: +0.60 [+0.34, +0.89] (bootstrap p=0.0000)
- cue T-R: +0.48 [+0.06, +0.95] (bootstrap p=0.0262)
- cue A-R: -0.57 [-0.91, -0.26] (bootstrap p=0.0002)
- cue T arm, X-swap minus answer-swap: +0.89 [+0.62, +1.21]
- final T-N: +0.00 [-0.01, +0.02] (bootstrap p=0.6310)
- final R-N: +0.00 [-0.00, +0.00] (bootstrap p=0.2112)
- final T-R: +0.00 [-0.01, +0.02] (bootstrap p=0.7726)
- final A-R: -0.02 [-0.05, +0.01] (bootstrap p=0.2558)
- final T arm, X-swap minus answer-swap: -0.01 [-0.03, +0.01]
- R cue J-lens swap: logit-diff shift toward partner +6.81 [+5.69, +7.75], flip rate 0.32
- R final J-lens swap: logit-diff shift toward partner +0.05 [+0.01, +0.08], flip rate 0.00
- T cue J-lens swap: logit-diff shift toward partner +6.05 [+4.99, +6.88], flip rate 0.12
- T final J-lens swap: logit-diff shift toward partner +0.06 [+0.01, +0.12], flip rate 0.00

### F2 (n units = 49)

| position | method | N | R | T |
|---|---|---|---|---|
| cue | jlens | +0.46 [+0.28, +0.65] | +0.93 [+0.55, +1.35] | +1.50 [+0.91, +2.17] |
| cue | jpp | +0.18 [+0.09, +0.29] | +0.29 [+0.11, +0.52] | +0.40 [+0.17, +0.68] |
| cue | rlens | +0.30 [+0.16, +0.46] | +0.64 [+0.35, +0.97] | +0.88 [+0.48, +1.34] |
| cue | logit | +0.00 [-0.00, +0.01] | +0.00 [+0.00, +0.00] | +0.00 [-0.00, +0.00] |
| cue | random | +0.00 [-0.00, +0.01] | +0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] |
| cue | answer | — | — | +0.87 [+0.39, +1.48] |
| final | jlens | +0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] |
| final | jpp | +0.00 [-0.00, +0.01] | +0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] |
| final | rlens | -0.00 [-0.01, +0.00] | +0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] |
| final | logit | +0.00 [-0.00, +0.01] | -0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] |
| final | random | +0.00 [-0.00, +0.01] | +0.00 [+0.00, +0.00] | +0.00 [-0.00, +0.00] |
| final | answer | — | — | +0.00 [+0.00, +0.00] |

Contrasts (J-lens X-swap):

- cue T-N: +1.05 [+0.55, +1.62] (bootstrap p=0.0000)
- cue R-N: +0.47 [+0.21, +0.78] (bootstrap p=0.0000)
- cue T-R: +0.57 [+0.21, +0.98] (bootstrap p=0.0004)
- cue T arm, X-swap minus answer-swap: +0.63 [+0.24, +1.06]
- final T-N: -0.00 [-0.00, +0.00] (bootstrap p=0.8470)
- final R-N: -0.00 [-0.00, +0.00] (bootstrap p=0.8482)
- final T-R: -0.00 [-0.00, +0.00] (bootstrap p=0.9608)
- final T arm, X-swap minus answer-swap: -0.00 [-0.00, -0.00]
- R cue J-lens swap: logit-diff shift toward partner +7.13 [+5.83, +8.45], flip rate 0.17
- R final J-lens swap: logit-diff shift toward partner +0.03 [+0.01, +0.05], flip rate 0.00
- T cue J-lens swap: logit-diff shift toward partner +7.67 [+6.15, +9.25], flip rate 0.18
- T final J-lens swap: logit-diff shift toward partner +0.03 [+0.01, +0.05], flip rate 0.00

## Primary tests (all units, J-lens, Holm-corrected over 4 T-N tests)

- F1 cue T-N: +1.36 [+0.92, +1.86], p=0.0000, Holm p=0.0000
- F1 final T-N: -0.00 [-0.01, +0.01], p=0.9842, Holm p=1.0000
- F2 cue T-N: +0.96 [+0.52, +1.48], p=0.0000, Holm p=0.0000
- F2 final T-N: -0.00 [-0.00, +0.00], p=0.9146, Holm p=1.0000
- F1 cue R-N (support criterion): +0.94 [+0.55, +1.40], p=0.0000
- F1 final R-N (support criterion): -0.00 [-0.00, +0.00], p=0.8654
- F2 cue R-N (support criterion): +0.47 [+0.20, +0.79], p=0.0000
- F2 final R-N (support criterion): +0.00 [-0.00, +0.01], p=0.2312

## Pre-registered decision (cue position)

- F1: T-N +1.36 [+0.92, +1.86] (Holm p=0.0000), R-N +0.94 [+0.55, +1.40] -> **SUPPORTED**
- F2: T-N +0.96 [+0.52, +1.48] (Holm p=0.0000), R-N +0.47 [+0.20, +0.79] -> **SUPPORTED**

## Ablation (mid band; J-space top-10 minus norm-matched random-token control)

| family | arm | J-space drop | matched-control drop | difference |
|---|---|---|---|---|
| F1 | N | +0.10 [+0.02, +0.20] | +0.42 [+0.21, +0.69] | -0.32 [-0.55, -0.13] |
| F1 | A | +0.23 [-0.06, +0.53] | -0.07 [-0.27, +0.12] | +0.30 [-0.03, +0.66] |
| F1 | R | +0.01 [-0.06, +0.10] | +0.00 [-0.07, +0.10] | +0.01 [-0.10, +0.12] |
| F1 | T | +5.13 [+4.51, +5.79] | +4.89 [+4.46, +5.31] | +0.24 [-0.34, +0.85] |
| F2 | N | +0.50 [+0.23, +0.81] | -0.06 [-0.15, +0.04] | +0.56 [+0.33, +0.80] |
| F2 | R | +1.38 [+0.70, +2.19] | +0.15 [+0.05, +0.27] | +1.23 [+0.56, +2.03] |
| F2 | T_latent | +1.42 [+0.81, +2.11] | +0.19 [+0.07, +0.36] | +1.23 [+0.64, +1.91] |
| F2 | T_instr | +1.25 [+0.74, +1.81] | +0.23 [+0.10, +0.41] | +1.02 [+0.51, +1.58] |
| F2 | T_letter | +1.28 [+1.01, +1.56] | +1.69 [+1.48, +1.90] | -0.41 [-0.66, -0.16] |

## Exploratory: final-token counterfactual patch, with and without J-clamp

| family | arm | patch drop | clamped drop | mediated fraction |
|---|---|---|---|---|
| F1 | A | +2.77 | +2.45 | 0.12 |
| F1 | N | -0.00 | -0.00 | 0.10 |
| F1 | R | +0.00 | +0.00 | 0.38 |
| F1 | T | -0.02 | -0.02 | 0.02 |
| F2 | N | -0.01 | -0.01 | 0.08 |
| F2 | R | +0.00 | -0.00 | 2.18 |
| F2 | T_instr | +0.00 | -0.00 | 6.18 |
| F2 | T_latent | -0.00 | -0.00 | 0.18 |
| F2 | T_letter | -0.15 | -0.17 | -0.11 |

## Readout (descriptive): share of units where X has rank <= 10 at some layer in the swap band

Swap band: L6–L14.

| family | arm | reader | cue hit | cue FP (other X) | final hit | final FP |
|---|---|---|---|---|---|---|
| F1 | A | jlens | 0.98 | 0.15 | 0.11 | 0.00 |
| F1 | A | jpp | 0.98 | 0.22 | 0.22 | 0.01 |
| F1 | A | rlens | 0.92 | 0.12 | 0.11 | 0.00 |
| F1 | A | logit | 0.20 | 0.07 | 0.00 | 0.00 |
| F1 | N | jlens | 0.97 | 0.13 | 0.00 | 0.00 |
| F1 | N | jpp | 1.00 | 0.20 | 0.00 | 0.00 |
| F1 | N | rlens | 0.89 | 0.14 | 0.00 | 0.00 |
| F1 | N | logit | 0.22 | 0.10 | 0.00 | 0.00 |
| F1 | R | jlens | 0.94 | 0.14 | 0.02 | 0.00 |
| F1 | R | jpp | 1.00 | 0.20 | 0.14 | 0.12 |
| F1 | R | rlens | 0.91 | 0.12 | 0.00 | 0.00 |
| F1 | R | logit | 0.22 | 0.10 | 0.00 | 0.00 |
| F1 | T | jlens | 0.98 | 0.15 | 0.00 | 0.00 |
| F1 | T | jpp | 1.00 | 0.22 | 0.11 | 0.12 |
| F1 | T | rlens | 0.94 | 0.15 | 0.00 | 0.00 |
| F1 | T | logit | 0.19 | 0.10 | 0.00 | 0.00 |
| F2 | N | jlens | 0.95 | 0.04 | 0.00 | 0.00 |
| F2 | N | jpp | 1.00 | 0.02 | 0.00 | 0.00 |
| F2 | N | rlens | 0.98 | 0.03 | 0.00 | 0.00 |
| F2 | N | logit | 0.13 | 0.02 | 0.02 | 0.00 |
| F2 | R | jlens | 0.98 | 0.06 | 0.04 | 0.01 |
| F2 | R | jpp | 1.00 | 0.04 | 0.00 | 0.00 |
| F2 | R | rlens | 0.95 | 0.07 | 0.02 | 0.02 |
| F2 | R | logit | 0.16 | 0.03 | 0.00 | 0.00 |
| F2 | T_instr | jlens | 0.96 | 0.04 | 0.05 | 0.00 |
| F2 | T_instr | jpp | 1.00 | 0.03 | 0.04 | 0.00 |
| F2 | T_instr | rlens | 0.98 | 0.03 | 0.04 | 0.01 |
| F2 | T_instr | logit | 0.13 | 0.01 | 0.00 | 0.00 |
| F2 | T_latent | jlens | 0.96 | 0.04 | 0.24 | 0.01 |
| F2 | T_latent | jpp | 1.00 | 0.03 | 0.16 | 0.01 |
| F2 | T_latent | rlens | 0.98 | 0.03 | 0.04 | 0.01 |
| F2 | T_latent | logit | 0.13 | 0.01 | 0.00 | 0.00 |
| F2 | T_letter | jlens | 0.96 | 0.05 | 0.00 | 0.00 |
| F2 | T_letter | jpp | 1.00 | 0.03 | 0.04 | 0.02 |
| F2 | T_letter | rlens | 0.98 | 0.03 | 0.02 | 0.02 |
| F2 | T_letter | logit | 0.09 | 0.01 | 0.00 | 0.00 |

Neutral-prompt base rate (J-lens, per position, max over swap band) of each concept token reaching rank <= 10:

- F1: mean 0.0000; highest: Swedish 0.000, Spanish 0.000, Portuguese 0.000, Polish 0.000, Italian 0.000
- F2: mean 0.0034; highest: Slovakia 0.074, Saudi Arabia 0.074, Austria 0.019, Italy 0.012, Lithuania 0.004
