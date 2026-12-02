from dataclasses import replace

import torch
import transformers
from jlens import JacobianLens

from jsr.city_pilot import answer, run_pilot, summarize
from jsr.models import MODELS


def test_answers():
    assert (answer("Peru", "first"), answer("Peru", "second"), answer("Peru", "last")) == ("P", "E", "U")


def test_pilot_runs_on_tiny_model():
    spec = MODELS["llama3.1-8b-it"]
    tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.model_revision)
    tok.pad_token = tok.eos_token
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    model = transformers.LlamaForCausalLM(cfg).eval()
    lens = JacobianLens({l: torch.eye(32) + 0.1 * torch.randn(32, 32) for l in range(3)}, n_prompts=1, d_model=32)
    import jsr.city_pilot as cp

    original = cp.generate
    cp.generate = lambda m, t, items, d, **k: [it.answer.strip() for it in items]  # pretend all answers are right
    try:
        result = run_pilot(model, tok, replace(spec, chat=False), lens, layers=(1,), operations=("second",))
    finally:
        cp.generate = original
    table = summarize(result, n_boot=50)
    assert result["cities_known"] > 200 and table["second"]["twohop_accuracy"] == 1.0
    assert "shift_all" in table["second"] and "flip_correct" in table["second"]
