import torch

from jsr.complex_tasks import arith_items, score
from jsr.lens_penalty import penalty_positions
from jsr.models import Handles, capture, encode_items
from jsr.tasks import get_family
from jsr.workspace_dir import increments, random_like, steer


def test_penalty_window_all_contains_late(tok, spec):
    items = get_family("antonym_letter").items("transform", ["hot", "early"])[:4]
    b = encode_items(tok, spec, items)
    late = penalty_positions(b)
    allw = penalty_positions(b, window="all")
    assert (allw | late).eq(allw).all() and allw.sum() > late.sum()
    assert not allw[:, :4].any() and not (allw & ~b.attention_mask.bool()).any()


def test_arith_values_and_scoring():
    for it in arith_items(3, 20):
        expr = it.user.split("What is ")[1].split("?")[0]
        assert eval(expr) == int(it.answer)
    assert score("arith_d1", "3 * 5 = 15", "15") and not score("arith_d1", "14", "15")
    assert score("gsm8k_cot", "steps 3 4\nAnswer: 12", "12")
    assert score("capital_next", " q", "Q")


def test_steer_shifts_residual(tiny, tok, spec):
    items = get_family("capital_letter").items("transform", ["France"])[:2]
    b = encode_items(tok, spec, items)
    h = Handles(tiny)
    v = {1: torch.ones(32), 2: 3 * torch.ones(32)}
    inc = increments(v)
    assert torch.allclose(inc[2], 2 * torch.ones(32))
    with capture(h, [2]) as s0:
        tiny(input_ids=b.input_ids, attention_mask=b.attention_mask)
    with steer(tiny, {2: inc[2]}, 1.0), capture(h, [2]) as s1:
        tiny(input_ids=b.input_ids, attention_mask=b.attention_mask)
    assert torch.allclose(s1[2] - s0[2], 2 * torch.ones_like(s0[2]), atol=1e-4)
    r = random_like(inc)
    assert abs(r[2].norm() - inc[2].norm()) < 1e-4


def test_shared_combine_and_cosine():
    import torch
    from jsr.shared_dir import combine, cosine_table

    a = {3: torch.tensor([2.0, 0.0]), 4: torch.tensor([0.0, 1.0])}
    b = {3: torch.tensor([0.0, 4.0]), 4: torch.tensor([0.0, 3.0])}
    c = combine([a, b])
    assert torch.allclose(c[3].norm(), torch.tensor(3.0))  # mean norm of 2 and 4
    assert torch.allclose(c[3] / c[3].norm(), torch.tensor([1.0, 1.0]) / 2 ** 0.5)
    assert torch.allclose(c[4], torch.tensor([0.0, 2.0]))
    t = cosine_table({"x": a, "y": b}, [3, 4])
    assert abs(t[3]["x|y"]) < 1e-6 and abs(t[4]["x|y"] - 1) < 1e-6


def test_class_mean_basis_and_mean_penalty():
    import torch
    from jsr.concept_ablate import class_mean_basis, random_basis
    from jsr.lens_penalty import MeanPenalty

    X = torch.tensor([[1.0, 0, 0], [1.2, 0, 0], [-1.0, 0, 0], [-1.1, 0, 0]])
    Q, mu = class_mean_basis(X, ["a", "a", "b", "b"])
    assert Q.shape == (3, 1) and abs(abs(float(Q[0, 0])) - 1) < 1e-5
    R = random_basis(5, 2, seed=0)
    assert torch.allclose(R.T @ R, torch.eye(2), atol=1e-5)

    class P(torch.nn.Module):
        def __init__(self, v): super().__init__(); self.v = v
        def score(self, *a): return torch.full((2,), self.v)
    mp = MeanPenalty([P(1.0), P(3.0)])
    with torch.no_grad():
        assert torch.allclose(mp.score(None, None, None, None), torch.tensor([2.0, 2.0]))
    draws = [float(mp.score(None, None, None, None)[0]) for _ in range(200)]  # grad on: one lens per call
    assert set(draws) == {1.0, 3.0} and abs(sum(draws) / len(draws) - 2.0) < 0.3
