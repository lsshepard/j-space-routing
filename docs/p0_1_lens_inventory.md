# P0.1: Which pre-fitted lenses exist (checked 2026-11-29)

Source: Hugging Face `neuronpedia/jacobian-lens` (code: `anthropics/jacobian-lens`, reference impl, unmaintained).

## Qwen3.5 family

| Model | J-lens | J++ lens | R-lens | Oracle adapter |
|---|---|---|---|---|
| Qwen3.5-0.8B (instruct) | yes | yes | - | yes |
| Qwen3.5-2B (instruct) | yes | yes | - | yes |
| Qwen3.5-2B-Base | yes | - | - | - |
| Qwen3.5-4B (instruct) | yes (x2: Neuronpedia + n1000 fit) | yes | yes | - |
| **Qwen3.5-9B (instruct)** | **no** | yes | - | - |
| Qwen3.5-9B-Base | yes | - | - | - |
| Qwen3.5-27B | yes | - | - | - |

**Note:** there is **no J-lens for Qwen3.5-9B instruct**, only for `-Base`. The 9B instruct model has
only a J++ lens. That lens is a different method (Ayonrinde & Lindsey 2026), fit on 64 prompts, target layer 31, `rlens` LRP mode.

Other ~8B options that have J, J++ and R lenses: `Llama-3.1-8B-Instruct`. `Qwen3-8B` has a J-lens only.

## Fit cost (from Neuronpedia convergence logs, 1x B200, bf16, seq_len 128)

| Model | Prompts to convergence | s/prompt | Total |
|---|---|---|---|
| Qwen3.5-9B-Base | 458 | 14.5 | 1.84 h |
| Qwen3.5-4B | 417 | 5.6 | 0.64 h |

Lens files are about 1.04 GB for 9B (31 layers x 4096^2, fp16). The README says quality saturates fast and ~100 prompts is usable.

## Architecture caveats

- Qwen3.5-9B is `Qwen3_5ForConditionalGeneration`: multimodal, and hybrid. It uses linear attention (Gated DeltaNet) with full attention every 4th layer.
  It needs transformers 5.x (the fits used 5.11.0 and torch 2.11). Check that `jlens.from_hf` handles it before building on it.
- Lenses were fit on wikitext. Our prompts are instruction-style, so check lens quality on our distribution, not only theirs.

## Decision options

1. Fit our own J-lens on Qwen3.5-9B instruct. Cost: about 2 h on a B200, about 4-6 h on an H100/A100-80GB. **Recommended**:
   it's cheap, and we need the fitting pipeline anyway for Phase 3 (refitting after fine-tuning). Use the 9B J++ lens as a robustness check.
2. Use Qwen3.5-9B-Base with the pre-fitted J-lens and few-shot prompts. This needs no fitting, but the base model is weaker at instructed transformations.
3. Develop on Qwen3.5-4B, which has J, J++ and R lenses pre-fitted and runs ~3x faster. Do the main runs on 9B.

## Who released which lens (what "open source" covers)

- **J-lens:** Anthropic released the code with the workspace paper (Gurnee et al. 2026). Most of the hosted fits are by Neuronpedia.
- **J++ lens:** Ayonrinde & Lindsey (Anthropic Fellows). Code at `safety-research/jpp_lens`, Apache-2.0. This came after the paper.
- **R-lens:** Blank, Bhatia & Nanda. External to Anthropic, Apache-2.0.
- **Oracle lens:** Anthropic did not release one. Neuronpedia trained its own adapters for Qwen3.5-0.8B/2B and Qwen3.6-27B,
  following the method in App. A.9.2 of the paper. These are reimplementations on small models, not Anthropic's oracle.
- **Template lens:** no public release found.
