"""Checks for ecgq.quant and ecgq.analysis. Run: python -m tests.test_quant"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from ecgq.analysis import _auroc_cols
from ecgq.model import xresnet1d101
from ecgq.quant import QuantLayer, calibrate, fold_bn, quantize_model, weight_scale


def random_bn_model(seed=0):
    torch.manual_seed(seed)
    m = xresnet1d101(71)
    with torch.no_grad():  # non-trivial BatchNorm statistics and affine parameters
        for bn in m.modules():
            if isinstance(bn, nn.BatchNorm1d):
                bn.running_mean.normal_(0, 0.5)
                bn.running_var.uniform_(0.5, 2.0)
                bn.weight.uniform_(0.5, 1.5)
                bn.bias.normal_(0, 0.2)
    return m.eval()


def test_fold_bn_exact():
    m = random_bn_model()
    x = torch.randn(16, 12, 250)
    f = fold_bn(m)
    assert not any(isinstance(z, nn.BatchNorm1d) for z in f.modules())
    err = (m(x) - f(x)).abs().max().item()
    assert err < 1e-3 * m(x).abs().max().item(), err


def test_32bit_is_identity_and_8bit_is_close():
    m = random_bn_model()
    x = torch.randn(16, 12, 250)
    ref = fold_bn(m)(x)
    q32 = quantize_model(m, 32, 32)
    assert torch.allclose(q32(x), ref, atol=1e-5)
    q8 = calibrate(quantize_model(m, 8, 8), torch.randn(64, 12, 250))
    rel = ((q8(x) - ref).norm() / ref.norm()).item()
    assert rel < 0.1, rel
    n_q = sum(isinstance(z, QuantLayer) for z in q8.modules())
    n_w = sum(isinstance(z, (nn.Conv1d, nn.Linear)) for z in m.modules())
    assert n_q == n_w, (n_q, n_w)


def test_mse_range_never_worse_than_minmax():
    torch.manual_seed(1)
    w = torch.randn(64, 32, 5) * torch.rand(64, 1, 1)
    w[0, 0, 0] = 8.0  # outlier
    for bits in (2, 4, 8):
        qmax = 2 ** (bits - 1) - 1
        def err(s):
            s = s[:, None, None]
            return ((torch.clamp(torch.round(w / s), -qmax, qmax) * s - w) ** 2).sum()
        assert err(weight_scale(w, bits, "mse")) <= err(weight_scale(w, bits, "minmax")) + 1e-6


def test_straight_through_gradient():
    m = random_bn_model()
    q = calibrate(quantize_model(m, 4, 8), torch.randn(32, 12, 250))
    q.train()
    q(torch.randn(4, 12, 250)).sum().backward()
    g = [p.grad for p in q.parameters() if p.requires_grad]
    assert all(t is not None for t in g) and sum(t.abs().sum() for t in g) > 0


def test_fast_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = (rng.random((500, 6)) < 0.1).astype(float)
    s = np.round(rng.random((500, 6)) + 0.3 * y, 1)  # coarse scores -> many ties
    fast = _auroc_cols(y, s)
    ref = [roc_auc_score(y[:, j], s[:, j]) for j in range(6)]
    assert np.allclose(fast, ref), (fast, ref)


def test_enable_qat_keeps_forward_and_trains_scales():
    m = random_bn_model()
    x = torch.randn(8, 12, 250)
    q = calibrate(quantize_model(m, 4, 8), torch.randn(32, 12, 250))
    before = q(x).detach()
    for z in q.modules():
        if isinstance(z, QuantLayer):
            z.enable_qat()
    assert torch.allclose(q(x), before, atol=1e-5)
    q(x).pow(2).mean().backward()
    s = [p for n, p in q.named_parameters() if n.endswith("w_scale")]
    assert len(s) == sum(isinstance(z, QuantLayer) for z in q.modules())
    assert all(p.grad is not None for p in s) and sum(p.grad.abs().sum() for p in s) > 0


def test_label_weights():
    from qat import label_weights
    w = label_weights([8, 100, 1000, 13404], cap=10)
    assert abs(w.mean() - 1) < 1e-9 and w[0] > w[1] > w[2] > w[3]
    raw = np.minimum(10, np.median([8, 100, 1000, 13404]) / np.array([8, 100, 1000, 13404]))
    assert np.allclose(w / w[0], raw / raw[0])  # cap applied before rescaling


def test_paired_difference_zero_for_identical_models():
    from ecgq.analysis import paired_gap_difference
    rng = np.random.default_rng(0)
    y = (rng.random((300, 8)) < 0.2).astype(float)
    ref, a = rng.random((300, 8)) + y, rng.random((300, 8)) + 0.5 * y
    g = {"low": np.array([0, 1, 2]), "high": np.array([5, 6, 7])}
    r = paired_gap_difference(y, ref, a, a.copy(), g, n_boot=50)
    assert r["point"]["G_a_minus_G_b"] == 0 and r["ci95"]["G_a_minus_G_b"] == [0.0, 0.0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
