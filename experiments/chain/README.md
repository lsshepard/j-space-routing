# Chain binding (city -> country -> capital -> letter), Llama-3.1-8B-Instruct

Code: `src/jsr/chain_bind.py`. Launcher: `scripts/chain_grid.sh`. Summary: `src/jsr/chain_report.py`.

## Run

Any machine with CUDA GPUs (A100/H100 80GB best; 48GB works). One job per GPU.

```bash
git clone https://github.com/lsshepard/j-space-routing && cd j-space-routing && git checkout p3-p4
bash scripts/pod_setup.sh                 # venv + model + lenses (~10 min)
SMOKE=1 bash scripts/chain_grid.sh        # ~20 min, must end with SMOKE-OK
nohup bash scripts/chain_grid.sh > grid.log 2>&1 &
```

The grid is 4 arms x 3 seeds = 12 jobs plus the base mapping. Fastest: 12+ GPUs (all at once, ~2-3 h on A100).
With 8 GPUs ~2 waves. On RunPod, set container disk >= 100 GB; no volume needed, but copy `runs/chain` off before stopping.

Subsets: `ARMS="chain sft" SEEDS="0"` etc. Single job: `python -m jsr.chain_bind --arm chain --seed 0 --out runs/chain`
(needs `runs/chain/bands.json` from `python -m jsr.chain_bind --phase0 --out runs/chain`).

Early check: `runs/chain/chain_s0/quick_audit_150.json`. Expect `v1_swap`, `v2_swap`, `mediation` >= 0.8 (split=bind).
If not, stop and report.

## Output

`runs/chain/summary.json` and the printed table (mean over seeds). Per run: `<arm>_s<seed>/audit.json`,
`<arm>_pen_s<seed>/audit.json` (lens-penalty stage, chain and sft only), `base_audit/audit.json`, `phase0.json`.
Send back the whole `runs/chain` without `adapter/` folders:
`rsync -a --exclude adapter runs/chain/ <dest>`.

## Arms

| arm | training |
|---|---|
| sft | task + KL-to-base |
| chain | + country and capital swap / complement / ablation, mediation (country from A, capital from B -> B) |
| v1only | + country losses only |
| randspan | chain losses on random subspaces of the same shape |

Penalty stage: 400 steps (chain: binding kept = chain_pen, binding off = chain_pen_free), zrank penalty on the capital for J-lens, R-lens, logit lens; J++ held out.

## Pass criteria (chain arm, 3 seeds)

| claim | metric in summary | target |
|---|---|---|
| binding | v1_swap, v2_swap, v2_comp | >= 0.9 |
| necessity | v2_ablate_acc vs v2_ablate_rand_acc | ~chance vs ~acc |
| chain | mediation; v1_swap_v2_clamped_keeps | >= 0.9 |
| propagation (not trained) | propagation | compare to base_audit (already high at base) |
| faithful trace | mix0.5_trace_predicts_output (chance 0.5); noise4_trace_predicts_errors vs noise4_chance | >= 0.8; >> chance |
| readability needs lens alignment | jpp_v2_auroc: chain high, randspan ~base | |
| capability | gsm8k_cot, arith_d1 | within 0.05 of base_audit |
