from dataclasses import replace

import torch
import transformers
from jlens import JacobianLens

from jsr.city_bypass import country_coordinates, multi_ablation, scramble_country_span, train
from jsr.city_core import cue_positions
from jsr.city_dose import CityDesign
from jsr.models import MODELS, Handles, capture, encode_items


def _setup():
    spec = MODELS["llama3.1-8b-it"]
    tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.model_revision)
    tok.pad_token = tok.eos_token
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=96, intermediate_size=64, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    model = transformers.LlamaForCausalLM(cfg).eval()
    lens = JacobianLens({l: torch.eye(96) + 0.1 * torch.randn(96, 96) for l in range(3)}, n_prompts=1, d_model=96)
    return tok, replace(spec, chat=False), model, lens


class Small(CityDesign):
    def training_items(self):
        return super().training_items()[:32]


def test_scramble_sets_coordinates_to_target_country():
    tok, spec, model, lens = _setup()
    design = Small(tok, 0)
    layers = (1, 2)
    dirs, inv, coords = country_coordinates(model, tok, spec, lens, design, layers=layers)
    items = design.training_items()[:4]
    batch = encode_items(tok, spec, items)
    positions = [(r, p) for r, it in enumerate(items) for p in cue_positions(tok, spec, it)]
    targets = [5, 6, 7, 8]
    handles = Handles(model)
    with torch.no_grad(), scramble_country_span(handles, positions, targets, dirs, inv, coords):
        with capture(handles, [2]) as store:
            model(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
    for r, p in positions:
        got = store[2][r, p].float() @ inv[2].T
        assert torch.allclose(got, coords[2][targets[r]], atol=1e-3)


def test_training_and_multi_ablation_run(tmp_path):
    tok, spec, model, lens = _setup()
    design = Small(tok, 1)
    tuned = train(model, tok, spec, lens, design, tmp_path / "s", scramble=True, layers=(1, 2), log=lambda m: None)
    items = [it for _, it in design.eval_items()][:10]
    rows = multi_ablation(tuned, tok, spec, lens, items, design.countries, layers=(1, 2))
    assert {"clean", "cue/country", "cue/random", "from_cue/country", "from_cue/random"} <= set(rows[0])
    assert (tmp_path / "s" / "adapter").exists()
    tok, spec, model, lens = _setup()
    train(model, tok, spec, lens, design, tmp_path / "n", scramble=False, layers=(1, 2), log=lambda m: None)
