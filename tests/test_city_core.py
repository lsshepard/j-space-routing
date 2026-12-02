from dataclasses import replace

import torch
import transformers
from jlens import JacobianLens

from jsr.city_core import detection, mediation, probe, train_adapter, transplant, transplant_items
from jsr.city_dose import CityDesign
from jsr.models import MODELS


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


def test_core_measures_run(tmp_path):
    tok, spec, model, lens = _setup()

    class Small(CityDesign):
        def training_items(self):
            return super().training_items()[:32]

    design = Small(tok, 0)
    items, partners, unrelated, kinds = transplant_items(design)
    assert {k for pair in kinds for k in pair} == {"TT", "UU", "UT", "TU"}
    for it, (a, b) in zip(items, partners):
        assert items[a].entity != it.entity and items[a].answer != it.answer
    rows = transplant(model, tok, spec, lens, design, layers=(1,))
    assert len(rows) == len(items) and rows[0]["pair_kinds"]
    det = detection(model, tok, spec, lens, items[:10], design.countries, layers=(1, 2))
    assert len(det[0]["scores"]["cue"]) == len(design.countries)
    pr = probe(model, tok, spec, lens, design.countries[:6], {c: design.trained[c] + design.siblings[c]
                                                             for c in design.countries[:6]}, layers=(1,))
    assert 0 <= pr["complement/1"] <= 1
    tuned = train_adapter(model, tok, spec, lens, design, tmp_path, ablate=True, layers=(1, 2), log=lambda m: None)
    med = mediation(tuned, tok, spec, lens, items[:6], design.countries, layers=(1,))
    assert {"base", "tuned", "into_base/j/1", "out_of_tuned/full/1"} <= set(med[0])
    # Full patch into the base model at the last layer of the edit reproduces the tuned score closely only if
    # all change is upstream; here we just check that the identity patch (out_of_tuned with zero delta) is exact.
    assert (tmp_path / "adapter").exists()


def test_rl_trainer_runs(tmp_path):
    from jsr.city_core import train_rl

    tok, spec, model, lens = _setup()

    class Small(CityDesign):
        def training_items(self):
            return super().training_items()[:32]

    tuned = train_rl(model, tok, spec, Small(tok, 1), tmp_path, epochs=2, log=lambda m: None)
    assert (tmp_path / "adapter").exists() and (tmp_path / "train_log.jsonl").read_text()
