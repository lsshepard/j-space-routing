import pytest
import torch
import transformers
from jlens import JacobianLens

from jsr.models import MODELS, ModelSpec


@pytest.fixture(scope="session")
def tok():
    t = transformers.AutoTokenizer.from_pretrained(MODELS["qwen3.5-0.8b"].hf_id)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    return t


@pytest.fixture(scope="session")
def spec():
    return ModelSpec("tiny", {}, chat_kwargs={"enable_thinking": False})


@pytest.fixture()
def tiny(tok):
    """Random 4-layer Llama with the Qwen tokenizer's vocab."""
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=4, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=512)
    return transformers.LlamaForCausalLM(cfg).eval()


@pytest.fixture()
def tiny_lens():
    torch.manual_seed(1)
    J = {l: torch.eye(32) + 0.1 * torch.randn(32, 32) for l in range(3)}
    return JacobianLens(J, n_prompts=1, d_model=32)
