from collections import Counter
from dataclasses import replace

import torch
import transformers
from jlens import JacobianLens

from jsr.city_dose import CONDITIONS, DOSE, N_COUNTRIES, TEMPLATES, CityDesign, city_item, train_and_evaluate
from jsr.models import MODELS
from jsr.p3_geo import validate_item


def _tok():
    spec = MODELS["llama3.1-8b-it"]
    tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.model_revision)
    tok.pad_token = tok.eos_token
    return tok


def test_design_rotation_and_prompts():
    tok = _tok()
    designs = [CityDesign(tok, s) for s in range(4)]
    for c in designs[0].countries:
        assert sorted(d.condition(c) for d in designs) == sorted(CONDITIONS)
    d = designs[0]
    assert len(d.countries) == N_COUNTRIES
    counts = Counter(it.meta["city"] for it in d.training_items())
    for c in d.countries:
        for city in d.trained[c]:
            assert counts.get(city, 0) == DOSE[d.condition(c)]
        assert all(city not in counts for city in d.siblings[c])
        for city in CITIESof(d, c):
            for t in range(len(TEMPLATES)):
                validate_item(tok, city_item(c, city, t))
    items = [it for _, it in d.eval_items()]
    partners, _ = d.assignment(items)
    for it, (a, b) in zip(items, partners):
        assert d.condition(items[a].entity) == "dose0" and items[a].answer != it.answer


def CITIESof(d, c):
    return d.trained[c] + d.siblings[c]


def test_tiny_training_and_eval(tmp_path):
    tok = _tok()
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    model = transformers.LlamaForCausalLM(cfg).eval()
    lens = JacobianLens({l: torch.eye(32) + 0.1 * torch.randn(32, 32) for l in range(3)}, n_prompts=1, d_model=32)

    class Small(CityDesign):
        def training_items(self):
            return super().training_items()[:32]

    design = Small(tok, 1)
    info = train_and_evaluate(model, tok, replace(MODELS["llama3.1-8b-it"], chat=False), lens, design, tmp_path,
                              layers=(1,), checkpoint_fractions=(1.0,), log=lambda m: None)
    assert info["steps"] == 2
    import json
    data = json.loads((tmp_path / "eval-step-2.json").read_text())
    roles = Counter(r["role"] for r in data["rows"])
    assert roles["trained"] == 2 * N_COUNTRIES and roles["sibling"] > 100
    assert len(data["onehop"]) == N_COUNTRIES and "1" in data["rows"][0]["readout_rank"]
