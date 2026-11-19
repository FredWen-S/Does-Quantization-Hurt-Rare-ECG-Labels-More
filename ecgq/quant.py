"""Simulated (fake) quantization for the xresnet1d models.

Scheme, following Nagel et al. 2021 (white paper, sections 2-3):
  * BatchNorm is folded first: into the preceding conv (Conv -> BN) or, in the head, into the
    following linear layer (BN -> Dropout -> Linear).
  * Weights: symmetric, per output channel, b bits (integer range [-(2^(b-1)-1), 2^(b-1)-1]).
    The per-channel clipping range is either max|w| ("minmax") or the one that minimises the
    squared quantization error over a grid of 100 clip ratios ("mse", default; matters below 8 bits).
  * Activations: asymmetric, per tensor, a bits, quantized at the INPUT of every conv and linear
    layer. Ranges come from min/max over a calibration set.
  * Every fake-quant uses the straight-through estimator. For QAT, `QuantLayer.enable_qat()` turns
    the per-channel weight scale into a learnable parameter trained with LSQ (Esser et al. 2020),
    initialised from the PTQ scale. BN stays statically folded during QAT (white paper, sec. 4.2).
    Activation ranges stay fixed at their calibrated values.

Simplification relative to a real INT8 kernel: residual additions, pooling and the output logits stay
in floating point; only the inputs and weights of conv/linear layers are quantized.
"""
import copy

import torch
import torch.nn as nn


# ---------------------------------------------------------------- fake quantization primitives
def fake_quant(x, scale, zero, qmin, qmax):
    q = torch.clamp(torch.round(x / scale) + zero, qmin, qmax)
    xq = (q - zero) * scale
    return x + (xq - x).detach()  # straight-through estimator


def _grad_scale(x, g):
    """Identity in the forward pass, gradient multiplied by g (LSQ, Esser et al. 2020)."""
    return (x - x * g).detach() + x * g


def _round_ste(x):
    return (torch.round(x) - x).detach() + x


def lsq_quant(x, scale, qmin, qmax, g):
    """Symmetric fake-quant with a learnable scale (LSQ): gradients reach both x and scale."""
    s = _grad_scale(scale, g)
    return torch.clamp(_round_ste(x / s), qmin, qmax) * s


def weight_scale(w, bits, method="mse", grid=100):
    """Per-output-channel symmetric scale for weight w (out, ...)."""
    qmax = 2 ** (bits - 1) - 1
    wf = w.detach().reshape(w.shape[0], -1)
    amax = wf.abs().amax(dim=1).clamp_min(1e-12)
    if method == "minmax":
        return amax / qmax
    best_err = torch.full_like(amax, float("inf"))
    best = amax / qmax
    for r in torch.linspace(1.0 / grid, 1.0, grid):
        s = (amax * r / qmax)[:, None]
        err = ((torch.clamp(torch.round(wf / s), -qmax, qmax) * s - wf) ** 2).sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best = torch.where(better, s[:, 0], best)
    return best


class ActQuant(nn.Module):
    """Asymmetric per-tensor activation quantizer with a min/max observer."""

    def __init__(self, bits=8):
        super().__init__()
        self.bits = bits
        self.register_buffer("lo", torch.tensor(float("inf")))
        self.register_buffer("hi", torch.tensor(float("-inf")))
        self.observe = False
        self.enabled = True

    def forward(self, x):
        if self.observe:
            self.lo = torch.minimum(self.lo, x.detach().min())
            self.hi = torch.maximum(self.hi, x.detach().max())
            return x
        if not self.enabled or self.bits >= 32:
            return x
        qmax = 2 ** self.bits - 1
        lo, hi = torch.clamp(self.lo, max=0.0), torch.clamp(self.hi, min=0.0)  # range must contain 0
        scale = ((hi - lo) / qmax).clamp_min(1e-12)
        zero = torch.round(-lo / scale)
        return fake_quant(x, scale, zero, 0, qmax)


class QuantLayer(nn.Module):
    """Wraps a Conv1d or Linear: quantize its input activation and its weight."""

    def __init__(self, layer, w_bits, a_bits, w_range="mse"):
        super().__init__()
        self.layer = layer
        self.w_bits, self.w_range = w_bits, w_range
        self.act = ActQuant(a_bits)
        self.register_buffer("w_scale", weight_scale(layer.weight, w_bits, w_range))

    def enable_qat(self):
        """Make the per-channel weight scale a learnable parameter (LSQ), initialised from PTQ."""
        if isinstance(self.w_scale, nn.Parameter) or self.w_bits >= 32:
            return
        s = self.w_scale.detach().clone()
        del self._buffers["w_scale"]
        self.w_scale = nn.Parameter(s)

    def qweight(self):
        if self.w_bits >= 32:
            return self.layer.weight
        w = self.layer.weight
        qmax = 2 ** (self.w_bits - 1) - 1
        shape = (-1,) + (1,) * (w.dim() - 1)
        if isinstance(self.w_scale, nn.Parameter):
            g = 1.0 / (w[0].numel() * qmax) ** 0.5
            return lsq_quant(w, self.w_scale.abs().clamp_min(1e-8).view(shape), -qmax, qmax, g)
        return fake_quant(w, self.w_scale.view(shape), 0, -qmax, qmax)

    def forward(self, x):
        x = self.act(x)
        w = self.qweight()
        if isinstance(self.layer, nn.Conv1d):
            return self.layer._conv_forward(x, w, self.layer.bias)
        return nn.functional.linear(x, w, self.layer.bias)


# ---------------------------------------------------------------- BatchNorm folding
def _bn_affine(bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return s, bn.bias - bn.running_mean * s


@torch.no_grad()
def fold_bn(model):
    """Return an eval-mode copy of `model` with every BatchNorm1d folded away (replaced by Identity)."""
    model = copy.deepcopy(model).eval()
    for seq in [m for m in model.modules() if isinstance(m, nn.Sequential)]:
        mods = list(seq.children())
        names = list(seq._modules.keys())
        for i, m in enumerate(mods):
            if not isinstance(m, nn.BatchNorm1d):
                continue
            s, t = _bn_affine(m)
            prev = mods[i - 1] if i > 0 else None
            nxt = next((n for n in mods[i + 1:] if not isinstance(n, nn.Dropout)), None)
            if isinstance(prev, nn.Conv1d):          # Conv -> BN
                prev.weight.mul_(s[:, None, None])
                b = prev.bias if prev.bias is not None else torch.zeros_like(s)
                prev.bias = nn.Parameter(b * s + t)
            elif isinstance(nxt, nn.Linear):         # BN -> (Dropout) -> Linear
                b = nxt.bias if nxt.bias is not None else torch.zeros(nxt.out_features)
                nxt.bias = nn.Parameter(b + nxt.weight @ t)
                nxt.weight.mul_(s[None, :])
            else:
                raise ValueError(f"cannot fold BatchNorm at {names[i]} in {seq}")
            seq._modules[names[i]] = nn.Identity()
    return model


# ---------------------------------------------------------------- building a quantized model
def weight_layers(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv1d, nn.Linear))]


def quantize_model(model, w_bits, a_bits=8, w_range="mse", keep_first_last=False):
    """Fold BN, then wrap every conv/linear in a QuantLayer. Activation ranges still need `calibrate`."""
    q = fold_bn(model)
    layers = weight_layers(q)
    first, last = layers[0][0], layers[-1][0]
    for name, m in layers:
        wb = 8 if keep_first_last and name in (first, last) and w_bits < 8 else w_bits
        parent = q.get_submodule(name.rsplit(".", 1)[0]) if "." in name else q
        parent._modules[name.rsplit(".", 1)[-1]] = QuantLayer(m, wb, a_bits, w_range)
    return q


@torch.no_grad()
def calibrate(qmodel, x, bs=512):
    """Run calibration windows x (N, 12, L) through the model to set activation ranges."""
    acts = [m for m in qmodel.modules() if isinstance(m, ActQuant)]
    for a in acts:
        a.observe = True
    qmodel.eval()
    for i in range(0, len(x), bs):
        qmodel(x[i:i + bs])
    for a in acts:
        a.observe = False
    return qmodel


def model_size_bits(qmodel):
    """Weight storage in bits (biases counted as 32-bit), for reporting compression."""
    total = 0
    for m in qmodel.modules():
        if isinstance(m, QuantLayer):
            total += m.layer.weight.numel() * min(m.w_bits, 32) + m.w_scale.numel() * 32
            if m.layer.bias is not None:
                total += m.layer.bias.numel() * 32
    return total
