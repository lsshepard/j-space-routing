from collections import Counter
from itertools import islice

import torch

from jsr.interventions import matched_edit, swap_delta
from jsr.p3_data import foil_assignments, make_design


def test_arithmetic_schedule_is_balanced_and_holdouts_are_disjoint():
    design = make_design(381)
    assert len(design.fixed) == 36 and len(design.varied) == 180
    assert set(design.fixed) < set(design.varied)
    assert not set(design.varied).intersection(design.evaluation["held_multiplier"])
    trained_pairs = {p.operands for p in design.varied}
    for name in ("new_pair", "new_sum", "development"):
        assert trained_pairs.isdisjoint(p.operands for p in design.evaluation[name])
    streams = [list(islice(design.training_stream(c, 0), 720)) for c in ("fixed", "resampled", "control")]
    for field in ("entity", "rule", "template"):
        assert Counter(getattr(x, field) for x in streams[0]) == Counter(getattr(x, field) for x in streams[1])
    assert Counter(x.answer for x in streams[2]) == Counter(x.answer for s in streams[:2] for x in s[:360])


def test_foils_preserve_the_downstream_operation():
    for problems in make_design(381).evaluation.values():
        for item, partners in zip(problems, foil_assignments(problems, 381)):
            assert len(set(partners)) == 2
            for partner in partners:
                p = problems[partner]
                assert p.multiplier == item.multiplier and p.total != item.total
                assert p.answer == p.total * item.multiplier and p.answer != item.answer


def test_batched_nonorthogonal_swap_and_norm_control():
    basis = torch.tensor([[[1., 0., 0.], [1., 2., 0.]], [[2., 1., 0.], [1., 3., 0.]]])
    coefficients = torch.tensor([[[1., 3.], [-2., 5.]], [[4., -1.], [5., 0.]]])
    perpendicular = torch.tensor([0., 0., 7.])
    residual = coefficients @ basis + perpendicular
    delta = swap_delta(residual, basis)
    assert torch.allclose(residual + delta, coefficients.flip(-1) @ basis + perpendicular, atol=2e-6)
    random = torch.randn_like(delta)
    control = matched_edit(residual, delta, random)
    assert torch.allclose((control - residual).norm(dim=-1), delta.norm(dim=-1), atol=2e-6)


def test_geography_balanced_design_and_exact_prompt_boundaries():
    from dataclasses import replace

    from transformers import AutoTokenizer

    from jsr.models import MODELS, encode_items
    from jsr.p3_geo import TRAIN_TEMPLATES, geography_foils, geography_item, make_geography_design

    spec = replace(MODELS["llama3.1-8b-it"], chat=False)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.model_revision)
    tok.pad_token = tok.eos_token
    design = make_geography_design(tok, 381)
    assert set(design.fixed) < set(design.varied)
    assert set(design.varied).isdisjoint(design.evaluation["held_operation"])
    trained = {p.country for p in design.varied}
    assert trained.isdisjoint(p.country for p in design.evaluation["development"])
    assert trained.isdisjoint(p.country for p in design.evaluation["new_country"])
    fixed = list(islice(design.training_stream("fixed", 0), 768))
    varied = list(islice(design.training_stream("resampled", 0), 768))
    for field in ("entity", "rule", "template"):
        assert Counter(getattr(i, field) for i in fixed) == Counter(getattr(i, field) for i in varied)
    for problems in design.evaluation.values():
        for original, partners in zip(problems, geography_foils(problems, 381)):
            assert all(problems[j].rule == original.rule and problems[j].answer != original.answer for j in partners)
    item = geography_item(design.evaluation["development"][0], TRAIN_TEMPLATES[0])
    start, stop = item.meta["cue"]
    assert item.prefix[start:stop].strip() == item.meta["problem"]["capital"]
    batch = encode_items(tok, spec, [item])
    assert batch.input_ids[0].tolist() == tok(item.prefix + item.answer).input_ids
    assert batch.labels[0, batch.prompt_len[0]:].tolist() == tok(item.answer, add_special_tokens=False).input_ids


def test_arithmetic_patch_separates_transported_answer_and_copies_donor_logits():
    import torch
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    from jsr.models import MODELS
    from jsr.p3_math_patch import ArithmeticPatcher, make_cases

    spec = MODELS["llama3.1-8b-it"]
    llama_tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.model_revision)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(llama_tok), hidden_size=16,
                                        intermediate_size=32, num_hidden_layers=2,
                                        num_attention_heads=2, num_key_value_heads=1)).eval()
    cases = make_cases()["confirmation"][:4]
    for recipient, changed, same in cases:
        assert recipient.total == same.total != changed.total
        assert recipient.multiplier != changed.multiplier == same.multiplier
        assert len({recipient.answer, changed.total * recipient.multiplier, changed.answer, same.answer}) == 4
    with torch.inference_mode():
        patcher = ArithmeticPatcher(model, llama_tok, None, cases)
        changed = patcher.run_sites(1, ("final_prompt", "closing_parenthesis"))["final_prompt"]["changed_sum"]
        donor = patcher.metrics(patcher.forward(patcher.changed), patcher.answers)
        torch.testing.assert_close(torch.tensor(changed["scores"]), torch.tensor(donor), atol=1e-5, rtol=1e-5)


def test_projected_refit_full_fit_parity(tiny, tok, tmp_path):
    from jsr.interventions import concept_directions
    from jsr.models import Handles
    from jsr.projected_refit import ProjectedLens, bank_fidelity, fit_projected
    from jsr.refit import refit

    tiny.eval()
    texts = ["A long enough calibration sentence with ordinary words. " * 6,
             "Another natural paragraph carries context over several phrases. " * 8,
             "short"]
    ids = (37, 12, 92, 386, 17)
    layers = (0, 2)
    dense = refit(tiny, tok, texts, source_layers=layers, dim_batch=4, max_seq_len=48)
    projected = fit_projected(tiny, tok, texts, ids, source_layers=layers, dim_batch=2, max_seq_len=48)
    assert dense.n_prompts == projected.n_prompts == 2
    path = tmp_path / "directions.pt"
    projected.save(path)
    reloaded = ProjectedLens.load(path)
    handles = Handles(tiny)
    for layer in layers:
        for query in (ids, (92, 37, 17)):
            expected = concept_directions(handles, dense, layer, query)
            got = concept_directions(handles, reloaded, layer, query)
            torch.testing.assert_close(got, expected, rtol=1e-5, atol=3e-7)
    assert path.is_file()
    projected_dense = ProjectedLens(ids, {layer: concept_directions(handles, dense, layer, ids)
                                         for layer in layers}, dense.n_prompts)
    validation = ["A distinct set of words is useful for checking the held-out rankings. " * 5]
    assert bank_fidelity(tiny, tok, reloaded, validation, layers, k=2) == bank_fidelity(
        tiny, tok, projected_dense, validation, layers, k=2)


def test_confirmatory_geography_plan_preserves_paired_exposure():
    from dataclasses import replace

    from transformers import AutoTokenizer

    from jsr.models import MODELS
    from jsr.p3 import _encode
    from jsr.p3_geo import GeographyDesign, geography_foils, geography_item
    from jsr.p3_study import PROMPTS_PER_SWEEP, make_plan

    mdl = MODELS["llama3.1-8b-it"]
    tokenizer = AutoTokenizer.from_pretrained(mdl.hf_id, revision=mdl.model_revision)
    completion_spec = replace(mdl, chat=False)
    plan = make_plan(tokenizer)
    assert len(plan["jobs"]) == 36
    left, right = (GeographyDesign.from_manifest(m) for m in plan["manifest"])
    assert [p.country for p in left.fixed] == [p.country for p in right.fixed]
    assert all(a.rule != b.rule for a, b in zip(left.fixed, right.fixed, strict=True))
    assert left.evaluation["new_country"] == right.evaluation["new_country"]
    assert len({p.country for p in left.fixed + left.evaluation["development"] + left.evaluation["new_country"]}) == 72
    for design in (left, right):
        fixed = list(islice(design.training_stream("fixed", 0), 192))
        varied = list(islice(design.training_stream("resampled", 0), 192))
        assert len({x.prefix for x in fixed}) == 96
        assert len({x.prefix for x in varied}) == 160
        assert [(it.entity, it.template) for it in fixed] == [(it.entity, it.template) for it in varied]
        assert Counter(it.rule for it in fixed) == Counter(it.rule for it in varied)
        assert all(step * plan["batch_size"] % len(fixed) == 0 for step in plan["checkpoints"])
        for name, n in PROMPTS_PER_SWEEP.items():
            problems = design.evaluation[name]
            assert len(problems) * len(design.test_templates) == n
            for template in design.test_templates:
                items = [geography_item(p, template) for p in problems]
                for item, foils in zip(items, geography_foils(problems, plan["split_seed"]), strict=True):
                    for foil in foils:
                        _encode(tokenizer, completion_spec, item, item.answer, items[foil].answer)


def test_factorial_geography_exact_training_counts():
    from transformers import AutoTokenizer

    from jsr.models import MODELS
    from jsr.p3_followup import CONDITIONS, FollowupDesign, make_plan

    spec = MODELS["llama3.1-8b-it"]
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.model_revision)
    plan = make_plan(tok)
    assert len(plan["jobs"]) == 24
    assert sum(plan["prompts_per_sweep"].values()) == 176
    rows = plan["batch_size"] * plan["checkpoints"][-1]
    four_roles = {}
    for manifest in plan["manifest"]:
        design = FollowupDesign.from_manifest(manifest)
        targets = [p.country for p in design.geography.fixed]
        assert len(set(targets)) == 32
        assert set(targets).isdisjoint(p.country for p in design.geography.evaluation["development"])
        assert set(targets).isdisjoint(p.country for p in design.geography.evaluation["new_country"])
        low, high = [list(islice(design.training_stream(c, 0), rows)) for c in CONDITIONS]
        assert [(x.entity, x.template) for x in low] == [(x.entity, x.template) for x in high]
        assert [(x.rule, x.prefix, x.answer) for x in low if x.rule in ("first_letter", "filler")] == [
            (x.rule, x.prefix, x.answer) for x in high if x.rule in ("first_letter", "filler")]
        assert Counter(x.rule for x in low) == Counter(x.rule for x in high)
        assert set(Counter(x.entity for x in low).values()) == {400}
        counts_low = Counter((x.entity, x.rule) for x in low)
        counts_high = Counter((x.entity, x.rule) for x in high)
        for country in targets:
            target = counts_low[country, "first_letter"]
            assert target in (100, 200)
            assert counts_low[country, "filler"] == 300 - target
            assert counts_high[country, "continent"] == counts_high[country, "language"] == 50
            assert {counts_low[country, "continent"], counts_low[country, "language"]} == {0, 100}
            four_roles.setdefault(country, set()).add((target, counts_low[country, "continent"]))
    assert all(len(roles) == 4 for roles in four_roles.values())


def test_factorial_contrast_scaling():
    import numpy as np

    from jsr.p3_factorial_analysis import components

    high = np.array([[True, True, False, False], [False, False, True, True]])
    effects = np.stack((4 + 2 * high, 7 + 7 * high), axis=1)
    assert {name: values.mean() for name, values in components(effects, high).items()} == {
        "repetition": 4.5, "variety": 5.5, "interaction": 5.0,
    }
