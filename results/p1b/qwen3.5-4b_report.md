# Phase 1b analysis: qwen3.5-4b

Primary metric: shift of the logit difference (partner answer minus clean answer) caused by the J-lens X-swap at the cue tokens, at single layers, averaged over the swap band and over partners. Positive = the output moves towards what the partner prompt would produce. Brackets: 95% bootstrap CI over units.

## Behaviour and clean confidence

| family | arm | n | acc | median clean log-prob | median margin |
|---|---|---|---|---|---|
| F1 | A | 64 | 0.27 | -3.01 | -1.44 |
| F1 | N | 64 | 1.00 | -0.04 | +4.75 |
| F1 | R | 64 | 1.00 | -0.12 | +3.81 |
| F1 | T | 64 | 0.27 | -1.69 | -0.94 |
| F2 | N | 55 | 0.98 | -0.39 | +2.56 |
| F2 | R | 55 | 0.93 | -0.03 | +5.38 |
| F2 | T_instr | 55 | 0.96 | -0.07 | +4.25 |
| F2 | T_latent | 55 | 0.98 | -0.07 | +4.50 |
| F2 | T_letter | 55 | 0.13 | -1.93 | -1.50 |

## All units


### F1 (n units = 64)

| condition | metric | N | A | R | T |
|---|---|---|---|---|---|
| jlens | shift (layer-mean) | +0.62 [+0.46, +0.81] | +1.91 [+1.37, +2.51] | +6.05 [+5.30, +6.82] | +5.19 [+4.46, +5.95] |
| jlens | shift (layer-max) | +0.96 [+0.73, +1.20] | +3.08 [+2.36, +3.87] | +7.76 [+6.90, +8.64] | +6.81 [+5.97, +7.66] |
| random | shift (layer-mean) | -0.01 [-0.02, +0.01] | +0.00 [-0.01, +0.01] | -0.01 [-0.01, +0.00] | -0.00 [-0.01, +0.01] |
| answer | shift (layer-mean) | — | — | — | +1.06 [+0.84, +1.30] |
| jlens_band | shift (layer-mean) | +0.68 [+0.51, +0.88] | +2.03 [+1.43, +2.70] | +6.12 [+5.28, +6.98] | +5.19 [+4.41, +6.00] |
| jlens | flip (layer-mean) | +0.00 [+0.00, +0.00] | +0.01 [+0.00, +0.02] | +0.25 [+0.17, +0.34] | +0.07 [+0.03, +0.11] |
| jlens | drop (layer-mean) | +0.01 [+0.00, +0.02] | +0.71 [+0.37, +1.13] | +0.91 [+0.59, +1.27] | +1.37 [+0.99, +1.82] |

Contrasts (primary metric):

- T-N: +4.57 [+3.89, +5.28] (p=0.0000, n=64)
  - same contrast, random swap: +0.00 [-0.02, +0.02]
- R-N: +5.42 [+4.75, +6.12] (p=0.0000, n=64)
  - same contrast, random swap: +0.00 [-0.01, +0.02]
- T-R: -0.86 [-1.20, -0.52] (p=0.0000, n=64)
  - same contrast, random swap: +0.00 [-0.01, +0.02]
- A-R: -4.14 [-4.69, -3.60] (p=0.0000, n=64)
  - same contrast, random swap: +0.01 [-0.01, +0.02]
- A-N: +1.29 [+0.74, +1.88] (p=0.0000, n=64)
  - same contrast, random swap: +0.01 [-0.01, +0.02]
- T arm, X-swap minus answer-swap: +4.13 [+3.51, +4.78] (n=64)
- N arm, J-lens minus random: +0.63 [+0.47, +0.81]
- A arm, J-lens minus random: +1.91 [+1.37, +2.51]
- R arm, J-lens minus random: +6.05 [+5.31, +6.82]
- T arm, J-lens minus random: +5.19 [+4.47, +5.95]

### F2 (n units = 55)

| condition | metric | N | R | T |
|---|---|---|---|---|
| jlens | shift (layer-mean) | +4.40 [+3.72, +5.10] | +9.85 [+8.38, +11.35] | +10.06 [+8.55, +11.60] |
| jlens | shift (layer-max) | +5.23 [+4.46, +6.03] | +12.17 [+10.48, +13.88] | +12.37 [+10.68, +14.06] |
| random | shift (layer-mean) | +0.00 [-0.01, +0.01] | +0.01 [-0.00, +0.02] | +0.00 [-0.00, +0.01] |
| answer | shift (layer-mean) | — | — | +7.23 [+5.81, +8.72] |
| jlens_band | shift (layer-mean) | +3.54 [+2.95, +4.18] | +7.06 [+5.81, +8.37] | +7.43 [+6.05, +8.89] |
| jlens | flip (layer-mean) | +0.09 [+0.04, +0.15] | +0.33 [+0.24, +0.42] | +0.31 [+0.23, +0.39] |
| jlens | drop (layer-mean) | +0.74 [+0.50, +0.99] | +2.16 [+1.59, +2.76] | +2.48 [+1.79, +3.23] |

Contrasts (primary metric):

- T-N: +5.66 [+4.66, +6.74] (p=0.0000, n=55)
  - same contrast, random swap: +0.00 [-0.01, +0.02]
- R-N: +5.46 [+4.49, +6.45] (p=0.0000, n=55)
  - same contrast, random swap: +0.01 [-0.01, +0.02]
- T-R: +0.20 [-0.45, +0.85] (p=0.5384, n=55)
  - same contrast, random swap: -0.00 [-0.02, +0.01]
- T arm, X-swap minus answer-swap: +2.85 [+1.32, +4.45] (n=54)
- N arm, J-lens minus random: +4.40 [+3.72, +5.10]
- R arm, J-lens minus random: +9.85 [+8.38, +11.34]
- T arm, J-lens minus random: +10.05 [+8.55, +11.60]

### Per-layer J-lens shift (descriptive, all units)

| family | arm | L6 | L7 | L8 | L9 | L10 | L11 | L12 | L13 | L14 |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | A | +1.35 | +1.46 | +1.89 | +1.73 | +1.75 | +1.47 | +2.57 | +2.59 | +2.38 |
| F1 | N | +0.54 | +0.56 | +0.62 | +0.60 | +0.58 | +0.52 | +0.75 | +0.74 | +0.70 |
| F1 | R | +4.62 | +5.26 | +6.07 | +5.87 | +5.82 | +5.59 | +7.15 | +7.16 | +6.89 |
| F1 | T | +3.93 | +4.40 | +5.05 | +4.95 | +4.97 | +4.87 | +6.24 | +6.26 | +6.03 |
| F2 | N | +3.01 | +3.97 | +4.45 | +4.56 | +4.66 | +4.67 | +4.79 | +4.76 | +4.72 |
| F2 | R | +4.78 | +7.88 | +9.97 | +10.77 | +10.97 | +10.89 | +11.18 | +11.15 | +11.11 |
| F2 | T_instr | +5.19 | +8.25 | +9.97 | +10.62 | +10.99 | +10.91 | +11.35 | +11.25 | +11.22 |
| F2 | T_latent | +5.44 | +8.30 | +10.20 | +10.76 | +11.04 | +10.99 | +11.61 | +11.57 | +11.40 |
| F2 | T_letter | +1.72 | +2.33 | +2.85 | +2.98 | +3.01 | +2.99 | +3.08 | +3.02 | +3.01 |

## Units correct in all scored arms


### F1 (n units = 17)

| condition | metric | N | A | R | T |
|---|---|---|---|---|---|
| jlens | shift (layer-mean) | +0.86 [+0.45, +1.32] | +1.44 [+0.82, +2.25] | +6.64 [+5.53, +7.63] | +5.78 [+4.66, +6.79] |
| jlens | shift (layer-max) | +1.23 [+0.71, +1.81] | +2.43 [+1.52, +3.58] | +8.41 [+7.15, +9.49] | +7.39 [+6.07, +8.56] |
| random | shift (layer-mean) | -0.01 [-0.03, +0.01] | +0.00 [-0.01, +0.01] | -0.01 [-0.03, +0.01] | +0.02 [-0.01, +0.05] |
| answer | shift (layer-mean) | — | — | — | +1.24 [+0.89, +1.69] |
| jlens_band | shift (layer-mean) | +0.94 [+0.49, +1.42] | +1.60 [+0.91, +2.46] | +6.81 [+5.69, +7.75] | +6.05 [+4.99, +6.88] |
| jlens | flip (layer-mean) | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.28 [+0.16, +0.42] | +0.09 [+0.02, +0.17] |
| jlens | drop (layer-mean) | +0.01 [-0.00, +0.02] | +0.10 [-0.01, +0.20] | +0.73 [+0.40, +1.16] | +1.03 [+0.76, +1.33] |

Contrasts (primary metric):

- T-N: +4.92 [+3.87, +5.91] (p=0.0000, n=17)
  - same contrast, random swap: +0.02 [-0.01, +0.06]
- R-N: +5.78 [+4.80, +6.71] (p=0.0000, n=17)
  - same contrast, random swap: -0.00 [-0.03, +0.02]
- T-R: -0.86 [-1.55, -0.17] (p=0.0172, n=17)
  - same contrast, random swap: +0.03 [-0.01, +0.06]
- A-R: -5.20 [-6.00, -4.33] (p=0.0000, n=17)
  - same contrast, random swap: +0.01 [-0.02, +0.04]
- A-N: +0.58 [-0.15, +1.45] (p=0.1400, n=17)
  - same contrast, random swap: +0.01 [-0.01, +0.04]
- T arm, X-swap minus answer-swap: +4.54 [+3.46, +5.56] (n=17)
- N arm, J-lens minus random: +0.87 [+0.46, +1.32]
- A arm, J-lens minus random: +1.44 [+0.82, +2.25]
- R arm, J-lens minus random: +6.65 [+5.54, +7.64]
- T arm, J-lens minus random: +5.76 [+4.63, +6.78]

### F2 (n units = 49)

| condition | metric | N | R | T |
|---|---|---|---|---|
| jlens | shift (layer-mean) | +4.35 [+3.58, +5.14] | +9.77 [+8.18, +11.36] | +10.19 [+8.51, +11.90] |
| jlens | shift (layer-max) | +5.15 [+4.29, +6.04] | +12.01 [+10.18, +13.85] | +12.43 [+10.58, +14.30] |
| random | shift (layer-mean) | +0.00 [-0.01, +0.01] | +0.01 [-0.00, +0.02] | +0.00 [-0.01, +0.01] |
| answer | shift (layer-mean) | — | — | +7.21 [+5.70, +8.82] |
| jlens_band | shift (layer-mean) | +3.51 [+2.84, +4.21] | +7.13 [+5.83, +8.45] | +7.67 [+6.15, +9.25] |
| jlens | flip (layer-mean) | +0.10 [+0.04, +0.17] | +0.33 [+0.24, +0.43] | +0.32 [+0.23, +0.41] |
| jlens | drop (layer-mean) | +0.74 [+0.49, +1.02] | +2.16 [+1.55, +2.81] | +2.59 [+1.82, +3.41] |

Contrasts (primary metric):

- T-N: +5.84 [+4.74, +6.99] (p=0.0000, n=49)
  - same contrast, random swap: +0.00 [-0.01, +0.01]
- R-N: +5.42 [+4.44, +6.43] (p=0.0000, n=49)
  - same contrast, random swap: +0.01 [-0.01, +0.02]
- T-R: +0.42 [-0.24, +1.07] (p=0.1910, n=49)
  - same contrast, random swap: -0.01 [-0.02, +0.01]
- T arm, X-swap minus answer-swap: +2.98 [+1.43, +4.63] (n=49)
- N arm, J-lens minus random: +4.35 [+3.58, +5.14]
- R arm, J-lens minus random: +9.76 [+8.17, +11.35]
- T arm, J-lens minus random: +10.19 [+8.51, +11.89]

## Pre-registered decision (Holm over the 2 T-N tests)

- F1: T-N +4.57 [+3.89, +5.28] (Holm p=0.0000), R-N +5.42 [+4.75, +6.12] -> **SUPPORTED**
- F2: T-N +5.66 [+4.66, +6.74] (Holm p=0.0000), R-N +5.46 [+4.49, +6.45] -> **SUPPORTED**
