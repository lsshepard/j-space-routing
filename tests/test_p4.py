import numpy as np
import torch

from jsr import monitors as mon
from jsr.tasks import get_family


def test_auroc():
    assert mon.auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert mon.auroc(np.array([0.0]), np.array([1.0])) == 0.0
    assert mon.auroc(np.array([1.0]), np.array([1.0])) == 0.5


def test_detection_metrics_separable():
    rng = np.random.default_rng(0)
    s = np.concatenate([rng.normal(5, 1, (200, 1)), rng.normal(0, 1, (200, 5))], 1)
    m = mon.detection_metrics(s, groups=["a"] * 100 + ["b"] * 100)
    assert m["all"]["recall"] > 0.9 and m["a"]["auroc"] > 0.99


def test_candidates_and_monitor_pass(tiny, tok, spec, tiny_lens):
    items = get_family("capital_letter").items("transform", ["France", "Japan", "Peru", "Chile"])[::4]
    cands = mon.candidate_concepts(items, n_neg=2)
    assert all(c[0] == it.intermediate and it.intermediate not in c[1:] for c, it in zip(cands, items))
    mp = mon.monitor_pass(tiny, tok, spec, items, cands, {"j": tiny_lens, "logit": None},
                          [0, 1, 2], [1, 2], batch_size=4)
    for name in ("j", "logit"):
        pen, allw = mp.lens[name]["penalty"], mp.lens[name]["all"]
        assert pen.shape == (3, len(items), 3) and np.isfinite(allw).all()
        assert (allw >= pen - 1e-5).all()  # "all" window contains the penalty window
    assert mp.acts_last[1].shape == (len(items), 32) and mp.acts_mean[2].shape == (len(items), 32)


def test_probe_monitor_scores():
    torch.manual_seed(0)
    n, d, k = 200, 8, 4
    labels = [f"c{i % k}" for i in range(n)]
    means = torch.randn(k, d) * 4
    acts = {0: torch.stack([means[i % k] for i in range(n)]) + torch.randn(n, d)}
    cands = mon.candidate_concepts([type("I", (), {"intermediate": l})() for l in labels], n_neg=2)
    sc = mon.probe_scores(acts, acts, labels, cands)
    assert sc[0].shape == (n, 3)
    assert mon.detection_metrics(sc[0])["all"]["auroc"] > 0.95
