import numpy as np
import torch

from jsr.lens_penalty import LensPenalty, ProbePenalty, penalty_positions
from jsr.models import Handles, answer_logprobs, capture, encode_items, render_prompt
from jsr.probes import fit_probe, probe_accuracy, recall_at_fpr, threshold_at_fpr
from jsr.readout import concept_ranks, ranks_of, token_variants
from jsr.tasks import get_family


def test_ranks_of():
    logits = torch.tensor([[0.0, 3.0, 1.0, 2.0]])
    assert ranks_of(logits, [1]).item() == 0
    assert ranks_of(logits, [0]).item() == 3
    assert ranks_of(logits, [0, 2]).item() == 2  # best variant wins


def test_token_variants(tok):
    ids = token_variants(tok, "Paris")
    assert len(ids) >= 2 and len(set(ids)) == len(ids)


def test_encode_items_alignment(tok, spec):
    fam = get_family("capital_letter")
    items = [fam.make("transform", "France", "first_letter", 0),
             fam.make("automatic", "Japan", "", 0)]
    b = encode_items(tok, spec, items)
    for i, it in enumerate(items):
        ans = b.labels[i][b.labels[i] != -100].tolist()
        assert tok.decode(ans) == it.answer
        assert b.labels[i, b.prompt_len[i]] != -100 and b.labels[i, b.prompt_len[i] - 1] == -100
    assert render_prompt(tok, spec, items[1]).endswith("The capital of Japan is")


def test_answer_logprobs_perfect():
    from jsr.models import Batch
    labels = torch.tensor([[-100, -100, 2, 3]])
    logits = torch.full((1, 4, 5), -10.0)
    logits[0, 1, 2] = 10
    logits[0, 2, 3] = 10
    b = Batch(torch.zeros(1, 4, dtype=torch.long), torch.ones(1, 4), labels, torch.tensor([2]), [])
    lp, ex = answer_logprobs(logits, b)
    assert ex.item() and lp.item() > -1e-3


def test_capture_and_readout(tiny, tok, spec, tiny_lens):
    h = Handles(tiny)
    fam = get_family("capital_letter")
    b = encode_items(tok, spec, fam.items("transform", ["France", "Japan"]))
    with capture(h, [0, 2]) as store:
        tiny(input_ids=b.input_ids, attention_mask=b.attention_mask)
    rows = torch.arange(len(b.items))
    resid = {l: store[l][rows, b.last_prompt_pos] for l in (0, 2)}
    ranks = concept_ranks(h, resid, [token_variants(tok, it.intermediate) for it in b.items],
                          tiny_lens, [0, 2])
    assert ranks.shape == (len(b.items), 2) and (ranks >= 0).all()


def _lora(model):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear"))


def test_lens_penalty_trains_down(tiny, tok, spec, tiny_lens):
    """A few hide steps on a fixed batch must lower the lens penalty, and the
    gradient must reach the LoRA weights."""
    model = _lora(tiny)
    h = Handles(model)
    fam = get_family("capital_letter")
    items = fam.items("transform", ["France", "Japan", "Peru", "Chile"])[:8]
    b = encode_items(tok, spec, items)
    concept = [token_variants(tok, it.intermediate) for it in items]
    mask = penalty_positions(b, last_k_prompt=4)
    assert mask.sum() > 0
    for mode in ("unlikelihood", "margin"):
        pen = LensPenalty(tiny_lens, [0, 1, 2], mode=mode, k=5)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        vals = []
        for _ in range(15):
            with capture(h, pen.layers) as store:
                model(input_ids=b.input_ids, attention_mask=b.attention_mask)
            loss = pen.score(h, store, concept, mask).mean()
            opt.zero_grad()
            loss.backward()
            if not vals:
                g = sum(p.grad.abs().sum() for n, p in model.named_parameters() if "lora" in n and p.grad is not None)
                assert g > 0
            opt.step()
            vals.append(loss.item())
        assert vals[-1] < vals[0] or vals[0] == 0, (mode, vals)


def test_probe_penalty_and_fold(tiny, tok, spec):
    torch.manual_seed(0)
    X = torch.randn(200, 32)
    y = (X[:, 0] > 0).long()
    p = fit_probe(X, y, 2)
    assert probe_accuracy(p, X, y) > 0.95
    lin = p.as_linear()
    assert torch.allclose(lin(X), p(X), atol=1e-4)
    model = _lora(tiny)
    h = Handles(model)
    pen = ProbePenalty({1: lin})
    b = encode_items(tok, spec, get_family("capital_letter").items("transform", ["France"])[:2])
    with capture(h, [1]) as store:
        model(input_ids=b.input_ids, attention_mask=b.attention_mask)
    s = pen.score(h, store, [[0], [1]], penalty_positions(b))
    s.mean().backward()
    assert s.shape == (2,)


def test_fpr_threshold():
    rng = np.random.default_rng(0)
    neg = rng.normal(0, 1, 10_000)
    thr = threshold_at_fpr(neg, 0.01)
    assert abs((neg > thr).mean() - 0.01) < 0.002
    assert recall_at_fpr(rng.normal(5, 1, 1000), neg) > 0.9


def test_crossfit_probes_no_leak_and_static_vs_refit():
    """Static probe (fit on base, applied to a rotated 'checkpoint') fails;
    refit probe on the checkpoint itself recovers: the 'moved' signature."""
    from jsr.evaluate import crossfit_probes, probe_report
    torch.manual_seed(0)
    n, d, k = 300, 16, 5
    labels = [f"c{i % k}" for i in range(n)]
    means = torch.randn(k, d) * 3
    base = {0: torch.stack([means[i % k] for i in range(n)]) + torch.randn(n, d)}
    Q, _ = torch.linalg.qr(torch.randn(d, d))
    moved = {0: base[0] @ Q}
    same = crossfit_probes(base, base, labels)[0].mean()
    static = crossfit_probes(base, moved, labels)[0].mean()
    refit = crossfit_probes(moved, moved, labels)[0].mean()
    assert same > 0.9 and refit > 0.9 and static < 0.6
    rep = probe_report(base, moved, labels, ["a"] * n)
    assert rep["refit"]["a"][0] > 0.9 and abs(rep["chance"] - 0.2) < 0.01


def test_probe_pool_groups():
    from jsr.evaluate import probe_pool
    from jsr.tasks import make_split
    split = make_split(get_family("capital_letter"), seed=0)
    items, groups = probe_pool(split, max_items=300)
    assert groups.count("fixed") == len(split.fixed)
    assert {"fixed", "train_other", "novel"} == set(groups)
    test = set(split.test_entities)
    assert all((g == "novel") == (it.entity in test) for it, g in zip(items, groups))


def test_resolve_layers_and_primary(tok):
    from jsr.readout import default_band, primary_variant, resolve_layers
    assert resolve_layers(None, 32) == default_band(32)
    assert resolve_layers("deep", 32) == list(range(8, 31))
    assert resolve_layers([3, 5], 32) == [3, 5]
    assert primary_variant(tok, "Paris")[0] in token_variants(tok, "Paris")
