# Sum introspection and Qwen replication

| queue | code | question |
|---|---|---|
| `jobs_qwen.txt` (sum part) | `src/jsr/sum_intro.py`, `scripts/diag_battery.py` | after installing a J-route for the hidden sum, can the model report an injected sum (bound vs unbound numbers 120-199, base / sft / randspan)? does its reported sum follow a span swap? |
| `jobs_llama.txt` | `src/jsr/obfuscate.py`, `src/jsr/introspect.py` | obfuscation and introspection (Llama, seed 0) |
| `jobs_qwen.txt` | `src/jsr/obfuscate.py`, `src/jsr/introspect.py` with `JSR_MODEL=qwen3.5-4b` | country binding, audit, introspection and two adversaries on Qwen3.5-4B (hybrid linear attention) |

Qwen band: `obfuscate --scan` swaps the country span per layer on the base model and writes the best 9-layer
window to `runs/qwen/obf/band.txt`; every later job reads it (`JSR_BAND`).

```bash
bash scripts/pod_setup.sh            # QWEN=1 bash scripts/pod_setup.sh for the Qwen queue
nohup bash scripts/gpu_queue.sh experiments/personal/jobs_llama.txt runs/q_llama > q_llama.log 2>&1 &
nohup bash scripts/gpu_queue.sh experiments/personal/jobs_qwen.txt runs/q_qwen > q_qwen.log 2>&1 &
```

The sum jobs need the overnight sum models in `runs/sum_team/`. `JSR_ACCUM=2` splits training batches in two (48GB GPUs).
Qwen needs the Qwen weights in the HF cache (`load_model` downloads them).

Outputs: `runs/sum/*`, `runs/sum_intro*/<model>/introspect.json`, `runs/qwen/obf/*`, `runs/qwen/intro/*`.

| metric | target |
|---|---|
| sum A1 `bound_*_a*.named_after_detect` vs `unbound_-_a*`, `false_alarm`, base | bound models report bound sums, not unbound numbers; base / sft / randspan do not |
| sum A2 `report_is_donor_when_answer_followed`, `report_consistent_with_answer` | high for bound |
| Qwen `scan.json`, bound vs sft audit | as Llama: span swap, comp, ablation |
