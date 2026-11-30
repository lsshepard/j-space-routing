# Phase 1b analysis: llama3.1-8b-it

Primary metric: shift of the logit difference (partner answer minus clean answer) caused by the J-lens X-swap at the cue tokens, at single layers, averaged over the swap band and over partners. Positive = the output moves towards what the partner prompt would produce. Brackets: 95% bootstrap CI over units.

## Behaviour and clean confidence

| family | arm | n | acc | median clean log-prob | median margin |
|---|---|---|---|---|---|
| F1 | A | 64 | 0.30 | -2.98 | -1.12 |
| F1 | N | 64 | 1.00 | -0.00 | +7.62 |
| F1 | R | 64 | 1.00 | -0.00 | +7.12 |
| F1 | T | 64 | 0.97 | -0.13 | +2.50 |
| F2 | N | 55 | 1.00 | -0.10 | +4.44 |
| F2 | R | 55 | 0.93 | -0.02 | +5.38 |
| F2 | T_instr | 55 | 0.98 | -0.03 | +5.25 |
| F2 | T_latent | 55 | 1.00 | -0.04 | +4.75 |
| F2 | T_letter | 55 | 1.00 | -0.02 | +5.62 |

## All units


### F1 (n units = 64)

| condition | metric | N | A | R | T |
|---|---|---|---|---|---|
| jlens | shift (layer-mean) | +0.59 [+0.40, +0.82] | +0.50 [+0.33, +0.72] | +3.94 [+3.17, +4.73] | +4.17 [+3.35, +5.02] |
| jlens | shift (layer-max) | +1.22 [+0.86, +1.64] | +1.60 [+1.03, +2.28] | +6.99 [+5.83, +8.22] | +7.55 [+6.18, +8.94] |
| random | shift (layer-mean) | +0.01 [-0.01, +0.02] | +0.00 [-0.01, +0.01] | -0.00 [-0.01, +0.01] | -0.00 [-0.01, +0.01] |
| answer | shift (layer-mean) | — | — | — | +0.50 [+0.39, +0.63] |
| jlens_band | shift (layer-mean) | +0.29 [+0.19, +0.40] | +0.09 [+0.05, +0.14] | +2.09 [+1.65, +2.56] | +2.27 [+1.76, +2.84] |
| jlens | flip (layer-mean) | +0.00 [+0.00, +0.00] | +0.01 [+0.00, +0.03] | +0.08 [+0.05, +0.12] | +0.08 [+0.05, +0.12] |
| jlens | drop (layer-mean) | +0.00 [+0.00, +0.00] | +0.11 [+0.05, +0.19] | +0.22 [+0.12, +0.33] | +0.43 [+0.25, +0.63] |

Contrasts (primary metric):

- T-N: +3.57 [+2.87, +4.31] (p=0.0000, n=64)
  - same contrast, random swap: -0.01 [-0.03, +0.01]
- R-N: +3.34 [+2.69, +4.04] (p=0.0000, n=64)
  - same contrast, random swap: -0.01 [-0.03, +0.01]
- T-R: +0.23 [-0.04, +0.50] (p=0.0958, n=64)
  - same contrast, random swap: -0.00 [-0.01, +0.01]
- A-R: -3.43 [-4.12, -2.77] (p=0.0000, n=64)
  - same contrast, random swap: +0.00 [-0.01, +0.02]
- A-N: -0.09 [-0.28, +0.10] (p=0.3462, n=64)
  - same contrast, random swap: -0.01 [-0.02, +0.01]
- T arm, X-swap minus answer-swap: +4.22 [+3.41, +5.09] (n=56)
- N arm, J-lens minus random: +0.59 [+0.39, +0.81]
- A arm, J-lens minus random: +0.50 [+0.33, +0.72]
- R arm, J-lens minus random: +3.94 [+3.17, +4.73]
- T arm, J-lens minus random: +4.17 [+3.35, +5.02]

### F2 (n units = 55)

| condition | metric | N | R | T |
|---|---|---|---|---|
| jlens | shift (layer-mean) | +3.15 [+2.57, +3.77] | +4.97 [+4.00, +6.01] | +5.61 [+4.55, +6.70] |
| jlens | shift (layer-max) | +4.51 [+3.76, +5.29] | +7.06 [+5.81, +8.37] | +8.33 [+6.91, +9.75] |
| random | shift (layer-mean) | -0.00 [-0.02, +0.01] | +0.00 [-0.01, +0.01] | -0.00 [-0.01, +0.01] |
| answer | shift (layer-mean) | — | — | +4.08 [+3.10, +5.16] |
| jlens_band | shift (layer-mean) | +1.03 [+0.85, +1.23] | +1.54 [+1.28, +1.82] | +1.53 [+1.26, +1.83] |
| jlens | flip (layer-mean) | +0.02 [+0.00, +0.05] | +0.14 [+0.08, +0.21] | +0.17 [+0.10, +0.23] |
| jlens | drop (layer-mean) | +0.12 [+0.06, +0.21] | +0.69 [+0.38, +1.04] | +0.99 [+0.58, +1.44] |

Contrasts (primary metric):

- T-N: +2.45 [+1.84, +3.09] (p=0.0000, n=55)
  - same contrast, random swap: +0.00 [-0.01, +0.02]
- R-N: +1.82 [+1.26, +2.42] (p=0.0000, n=55)
  - same contrast, random swap: +0.00 [-0.01, +0.02]
- T-R: +0.63 [+0.22, +1.05] (p=0.0034, n=55)
  - same contrast, random swap: -0.00 [-0.01, +0.01]
- T arm, X-swap minus answer-swap: +1.51 [+0.58, +2.43] (n=54)
- N arm, J-lens minus random: +3.16 [+2.58, +3.77]
- R arm, J-lens minus random: +4.97 [+4.01, +6.00]
- T arm, J-lens minus random: +5.61 [+4.54, +6.70]

### Per-layer J-lens shift (descriptive, all units)

| family | arm | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 | L13 | L14 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | A | +0.14 | +0.39 | +0.44 | +0.78 | +0.58 | +0.65 | +0.38 | +0.78 | +0.77 | +0.11 |
| F1 | N | +0.23 | +0.41 | +0.58 | +0.67 | +0.71 | +0.79 | +0.62 | +0.77 | +0.88 | +0.26 |
| F1 | R | +1.32 | +2.74 | +3.99 | +4.18 | +4.86 | +5.01 | +4.77 | +5.25 | +5.82 | +1.41 |
| F1 | T | +1.44 | +3.04 | +4.27 | +4.49 | +5.18 | +5.32 | +5.06 | +5.63 | +6.04 | +1.20 |
| F2 | N | +2.43 | +3.20 | +3.31 | +3.69 | +3.85 | +3.65 | +3.15 | +2.97 | +2.90 | +2.37 |
| F2 | R | +3.29 | +4.69 | +4.92 | +5.63 | +6.25 | +6.06 | +5.32 | +5.15 | +4.92 | +3.51 |
| F2 | T_instr | +3.60 | +5.58 | +5.70 | +6.54 | +7.49 | +7.29 | +6.34 | +6.24 | +5.55 | +3.18 |
| F2 | T_latent | +3.40 | +5.18 | +5.38 | +6.12 | +6.92 | +6.76 | +5.95 | +5.87 | +5.47 | +3.58 |
| F2 | T_letter | +2.28 | +3.23 | +3.50 | +4.31 | +4.93 | +4.61 | +3.98 | +3.81 | +3.60 | +2.58 |

## Units correct in all scored arms


### F1 (n units = 62)

| condition | metric | N | A | R | T |
|---|---|---|---|---|---|
| jlens | shift (layer-mean) | +0.60 [+0.41, +0.83] | +0.51 [+0.34, +0.74] | +3.99 [+3.22, +4.81] | +4.27 [+3.44, +5.14] |
| jlens | shift (layer-max) | +1.23 [+0.87, +1.66] | +1.64 [+1.06, +2.34] | +7.09 [+5.90, +8.33] | +7.73 [+6.37, +9.14] |
| random | shift (layer-mean) | +0.01 [-0.01, +0.02] | +0.00 [-0.01, +0.01] | -0.00 [-0.01, +0.01] | -0.00 [-0.01, +0.01] |
| answer | shift (layer-mean) | — | — | — | +0.52 [+0.39, +0.64] |
| jlens_band | shift (layer-mean) | +0.29 [+0.19, +0.40] | +0.09 [+0.05, +0.14] | +2.12 [+1.67, +2.61] | +2.34 [+1.82, +2.91] |
| jlens | flip (layer-mean) | +0.00 [+0.00, +0.00] | +0.01 [+0.00, +0.03] | +0.08 [+0.05, +0.12] | +0.09 [+0.05, +0.13] |
| jlens | drop (layer-mean) | +0.00 [+0.00, +0.00] | +0.12 [+0.05, +0.19] | +0.22 [+0.12, +0.34] | +0.43 [+0.25, +0.65] |

Contrasts (primary metric):

- T-N: +3.67 [+2.96, +4.42] (p=0.0000, n=62)
  - same contrast, random swap: -0.01 [-0.03, +0.01]
- R-N: +3.39 [+2.73, +4.11] (p=0.0000, n=62)
  - same contrast, random swap: -0.01 [-0.03, +0.01]
- T-R: +0.28 [+0.00, +0.54] (p=0.0456, n=62)
  - same contrast, random swap: -0.00 [-0.02, +0.01]
- A-R: -3.47 [-4.18, -2.81] (p=0.0000, n=62)
  - same contrast, random swap: +0.00 [-0.01, +0.02]
- A-N: -0.09 [-0.28, +0.11] (p=0.3846, n=62)
  - same contrast, random swap: -0.01 [-0.02, +0.01]
- T arm, X-swap minus answer-swap: +4.34 [+3.54, +5.19] (n=54)
- N arm, J-lens minus random: +0.59 [+0.40, +0.83]
- A arm, J-lens minus random: +0.51 [+0.34, +0.73]
- R arm, J-lens minus random: +3.99 [+3.22, +4.81]
- T arm, J-lens minus random: +4.27 [+3.45, +5.14]

### F2 (n units = 50)

| condition | metric | N | R | T |
|---|---|---|---|---|
| jlens | shift (layer-mean) | +3.15 [+2.52, +3.83] | +5.13 [+4.08, +6.27] | +5.76 [+4.62, +6.97] |
| jlens | shift (layer-max) | +4.46 [+3.64, +5.32] | +7.22 [+5.87, +8.66] | +8.44 [+6.91, +9.98] |
| random | shift (layer-mean) | -0.00 [-0.02, +0.01] | -0.00 [-0.01, +0.01] | -0.00 [-0.01, +0.01] |
| answer | shift (layer-mean) | — | — | +4.12 [+3.09, +5.26] |
| jlens_band | shift (layer-mean) | +1.00 [+0.81, +1.21] | +1.55 [+1.26, +1.86] | +1.53 [+1.23, +1.85] |
| jlens | flip (layer-mean) | +0.03 [+0.00, +0.06] | +0.15 [+0.09, +0.22] | +0.17 [+0.11, +0.25] |
| jlens | drop (layer-mean) | +0.13 [+0.06, +0.23] | +0.74 [+0.40, +1.14] | +1.06 [+0.61, +1.57] |

Contrasts (primary metric):

- T-N: +2.60 [+1.97, +3.29] (p=0.0000, n=50)
  - same contrast, random swap: +0.00 [-0.01, +0.02]
- R-N: +1.98 [+1.39, +2.62] (p=0.0000, n=50)
  - same contrast, random swap: +0.00 [-0.02, +0.02]
- T-R: +0.63 [+0.18, +1.06] (p=0.0056, n=50)
  - same contrast, random swap: -0.00 [-0.02, +0.01]
- T arm, X-swap minus answer-swap: +1.64 [+0.63, +2.66] (n=50)
- N arm, J-lens minus random: +3.16 [+2.52, +3.83]
- R arm, J-lens minus random: +5.13 [+4.09, +6.27]
- T arm, J-lens minus random: +5.76 [+4.62, +6.98]

## Pre-registered decision (Holm over the 2 T-N tests)

- F1: T-N +3.57 [+2.87, +4.31] (Holm p=0.0000), R-N +3.34 [+2.69, +4.04] -> **SUPPORTED**
- F2: T-N +2.45 [+1.84, +3.09] (Holm p=0.0000), R-N +1.82 [+1.26, +2.42] -> **SUPPORTED**
