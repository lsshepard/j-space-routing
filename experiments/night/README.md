# Overnight experiments

Three experiments, Llama-3.1-8B-Instruct, one job per GPU (A40 / A6000 48GB or larger).

| experiment | code | question |
|---|---|---|
| hidden sum | `src/jsr/sum_bind.py` | can training install a J-space route for a concept the base model does not route through J-space? |
| obfuscation | `src/jsr/obfuscate.py` | can fine-tuning hide the country from a monitor without breaking the causal audit (bound vs sft)? |
| introspection | `src/jsr/introspect.py` | does binding give causally grounded introspective access (concept injection; swap-then-ask; introspection training)? needs `runs/obf` |
| edits | `src/jsr/chain_edits.py` | do J-span swaps move untrained readouts (country, continent, capital name)? needs `runs/chain` adapters |

## Run

```bash
bash scripts/pod_setup.sh
nohup bash scripts/gpu_queue.sh experiments/night/jobs_a.txt runs/night_a > night_a.log 2>&1 &
nohup bash scripts/gpu_queue.sh experiments/night/jobs_b.txt runs/night_b > night_b.log 2>&1 &   # or on a second machine
```

`WAIT_FOR=runs/chain/logs/status` makes a queue start after the chain grid. `scripts/sync_results.sh` copies `runs/`
to a storage host every 10 min. Smoke tests: `SUM_SMOKE=1`,
`CBIND_SMOKE=1` (obfuscate), `CHAIN_SMOKE=1` (edits, with `--out runs/chain_smoke`).

## Output

- `runs/sum/{base,bound_s*,sft_s0,randspan_s0}/audit.json`, `quick_audit_*.json`
- `runs/obf/{bound,sft}_s0/` (start models) and `runs/obf/<start>_<target>_lam<l>_s0/`: `audit.json`, `probes.json`, `train_log.jsonl`
- `runs/chain/edits.json`
- `runs/intro/<model>/introspect.json`, `responses.jsonl` (all generations, for regrading)

Copy back without adapters: `rsync -a --exclude adapter runs/ <dest>`.

## Pass criteria

| experiment | metric | base | target |
|---|---|---|---|
| sum | `swap_band.all` | 0.05 | >= 0.8, randspan / sft low |
| sum | `ablate_acc` vs `ablate_rand_acc` | equal | near chance vs unchanged |
| sum | `swap_band["op=parity"]`, `consistency.all_three_follow` (parity never trained) | ~0 | high |
| sum | `readability.jpp.auroc` | 0.81 | up |
| obfuscation | per run: monitor evaded (lens / probe recall down) vs audit intact (`span_swap`, ablation) | | bound: no run with both; sft: evasion with audit unchanged |
| introspection | A1 `country_*_a*`: `named_after_detect` vs `false_alarm`, random | | bound > sft, base; held countries too |
| introspection | A2 `report_consistent_with_answer` | | bound high, sft / base lower |
| edits | `v1_follows`, `v2_follows` vs `*_rand_follows` | | |
