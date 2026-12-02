from collections import Counter
from dataclasses import replace

import pytest
import torch
import transformers
from jlens import JacobianLens

from jsr.models import MODELS
from jsr.p3_dose import BLOCK, DOSE, KINDS, N_COUNTRIES, SEEDS, DoseDesign, score_battery, train_and_evaluate


@pytest.fixture(scope="module")
def llama_tok():
    spec = MODELS["llama3.1-8b-it"]
    tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.model_revision)
    tok.pad_token = tok.eos_token
    return tok


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_latin_square_and_doses(llama_tok, kind):
    designs = [DoseDesign.build(llama_tok, s, kind) for s in SEEDS]
    assert len({d.countries for d in designs}) == 1
    for i in range(N_COUNTRIES):
        assert Counter(d.condition(i) for d in designs) == Counter(KINDS[kind])
    d = designs[0]
    items = d.training_items()
    by_country = Counter(it.entity for it in items)
    for i, (country, _, _) in enumerate(d.countries):
        condition = d.condition(i)
        expected = DOSE[condition] * (2 if condition in ("varied384", "cf64", "cf384") else 1)
        assert by_country.get(country, 0) == expected
        if condition.startswith("cf"):
            answers = Counter(it.answer.strip() for it in items if it.entity == country)
            assert answers == {d.cf_letters[i]: DOSE[condition], d.true_letter(i): DOSE[condition]}
            assert d.expected(i, 1) == d.cf_letters[i] != d.true_letter(i)
    for i, (a, b) in enumerate(d.partners()):
        assert d.condition(a) == d.condition(b) == "dose0" and i not in (a, b)
        assert d.true_letter(a) not in {d.true_letter(i), d.cf_letters[i]}
    assert len(d.eval_items(0)) == 2 * N_COUNTRIES == 2 * BLOCK * len(KINDS[kind])


def test_battery_and_training_run_on_tiny_model(llama_tok, tmp_path):
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=len(llama_tok), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                                   max_position_embeddings=512)
    model = transformers.LlamaForCausalLM(cfg).eval()
    lens = JacobianLens({l: torch.eye(32) + 0.1 * torch.randn(32, 32) for l in range(3)}, n_prompts=1, d_model=32)
    spec = replace(MODELS["llama3.1-8b-it"], chat=False)
    design = DoseDesign.build(llama_tok, 2, "cf")
    rows, extra = score_battery(model, llama_tok, spec, lens, design, 1, layers=(1, 2), batch_size=24, readout=True)
    assert len(rows) == 2 * N_COUNTRIES and len(extra["onehop"]) == 2 * N_COUNTRIES
    assert len(extra["sibling"]) == N_COUNTRIES and len(rows[0]["clean_letters"]) == 26
    layer = rows[0]["layers"][1]
    assert set(layer) >= {"clean", "concept", "random", "unrelated", "answer", "patch_full", "patch_j",
                          "ablate", "ablate_random", "concept_norm"}
    assert all(len(layer[k]) == 2 and len(layer[k][0]) == 3 for k in ("clean", "concept", "patch_j"))
    assert rows[0]["readout_rank"][1] >= 1

    class Small(DoseDesign):
        def training_items(self):
            return super().training_items()[:48]

    small = Small(design.countries, design.seed, design.kind, design.cf_letters)
    info = train_and_evaluate(model, llama_tok, spec, lens, small, tmp_path, batch_size=16, layers=(1,),
                              eval_batch_size=72, checkpoint_fractions=(1.0,))
    assert info["steps"] == 3
    assert (tmp_path / "original-step-0.json").exists() and (tmp_path / "original-step-3.json").exists()
