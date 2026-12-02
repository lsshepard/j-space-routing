import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch
import transformers
from jlens import JacobianLens

from jsr.city_dose import CityDesign
from jsr.city_recheck import train_and_recheck, trained_assignment
from jsr.models import MODELS


def _tok():
    spec = MODELS["llama3.1-8b-it"]
    tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.model_revision)
    tok.pad_token = tok.eos_token
    return tok


def test_trained_partners():
    tok = _tok()
    d = CityDesign(tok, 2)
    items = [it for _, it in d.eval_items()]
    partners, unrelated = trained_assignment(d, items)
    for it, (a, b), u in zip(items, partners, unrelated):
        for j in (a, b):
            assert d.condition(items[j].entity) != "dose0"
            assert items[j].entity != it.entity and items[j].answer != it.answer
        assert items[a].entity != items[b].entity and items[a].answer != items[b].answer
        assert not {it.entity, items[a].entity, items[b].entity} & set(u)


def test_tiny_recheck_and_analysis(tmp_path):
    tok = _tok()
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    lens = JacobianLens({l: torch.eye(32) + 0.1 * torch.randn(32, 32) for l in range(3)}, n_prompts=1, d_model=32)

    class Small(CityDesign):
        def training_items(self):
            return super().training_items()[:32]

    for seed in (0, 1):
        model = transformers.LlamaForCausalLM(cfg).eval()
        out = tmp_path / f"seed-{seed:02d}"
        info = train_and_recheck(model, tok, replace(MODELS["llama3.1-8b-it"], chat=False), lens, Small(tok, seed),
                                 out, layers=(1,), log=lambda m: None)
        assert info["steps"] == 2 and (out / "adapter" / "adapter_config.json").exists()
        (out / "done.json").write_text(json.dumps(info))
        data = json.loads((out / "eval-step-2.json").read_text())
        assert data["irrelevant"] and set(data["rows"][0]["swaps"]) == {"untrained_partners", "trained_partners"}
    script = Path(__file__).resolve().parents[1] / "scripts" / "city_recheck_analysis.py"
    summary = tmp_path / "summary.json"
    subprocess.run([sys.executable, str(script), str(tmp_path), "--out", str(summary)], check=True,
                   cwd=script.parent, capture_output=True)
    result = json.loads(summary.read_text())
    assert result["n_runs"] == 2 and "trained/trained_partners/push" in result["contrasts"]
    assert "trained/irrelevant_own" in result["contrasts"]
