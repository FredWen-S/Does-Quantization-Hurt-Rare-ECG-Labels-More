"""xresnet1d101 in plain PyTorch, matching helme/ecg_ptbxl_benchmarking.

Reference: code/models/xresnet1d.py and basic_conv1d.py in that repository (fastai v1 based).
Structure reproduced exactly:
  stem   : 3 x ConvBN-ReLU (12->32 stride 2, 32->32, 32->64), kernel 5, then MaxPool(3, 2, 1)
  blocks : bottleneck ResBlocks, expansion 4, layers [3, 4, 23, 3], widths 64 (x4 = 256 channels),
           stride 1 for the first stage and 2 afterwards, kernel 5
  head   : concat(max-pool, avg-pool) -> BN, Dropout(0.25), Linear(512, 128), ReLU
                                       -> BN, Dropout(0.5),  Linear(128, n_classes)
Initialisation: the benchmark builds the model (kaiming-normal convs and linears, zero biases) and then
applies `weight_init`, which resets every BatchNorm to weight 1, bias 0. So the "zero-gamma" BatchNorm
in the last conv of each block is NOT kept; all BatchNorms start at (1, 0).
"""
import torch
import torch.nn as nn


def conv_bn(ni, nf, ks, stride=1, act=True):
    layers = [nn.Conv1d(ni, nf, ks, stride=stride, padding=(ks - 1) // 2, bias=False),
              nn.BatchNorm1d(nf)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    """Bottleneck block (expansion 4): 1x1 -> kxk (strided) -> 1x1, plus identity path."""

    def __init__(self, ni, nf, stride, ks, expansion=4):
        super().__init__()
        ni, nout = ni * expansion, nf * expansion
        self.convs = nn.Sequential(
            conv_bn(ni, nf, 1),
            conv_bn(nf, nf, ks, stride=stride),
            conv_bn(nf, nout, 1, act=False),
        )
        idpath = []
        if stride != 1:
            idpath.append(nn.AvgPool1d(2, ceil_mode=True))
        if ni != nout:
            idpath.append(conv_bn(ni, nout, 1, act=False))
        self.idpath = nn.Sequential(*idpath)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.convs(x) + self.idpath(x))


class ConcatPool1d(nn.Module):
    def forward(self, x):
        return torch.cat([x.amax(dim=-1), x.mean(dim=-1)], dim=1)


def xresnet1d(layers, n_classes, in_channels=12, ks=5, ks_stem=5, expansion=4,
              stem_szs=(32, 32, 64), lin_ftrs=128, ps_head=0.5):
    """Plain nn.Sequential: [stem x3, maxpool, stage x4, head]; model[-1][-1] is the output layer."""
    stem_szs = [in_channels, *stem_szs]
    stem = [conv_bn(stem_szs[i], stem_szs[i + 1], ks_stem, stride=2 if i == 0 else 1)
            for i in range(3)]
    block_szs = [64 // expansion, 64, 64, 64, 64]
    stages = []
    for i, n_blocks in enumerate(layers):
        stride = 1 if i == 0 else 2
        stages.append(nn.Sequential(*[
            ResBlock(block_szs[i] if j == 0 else block_szs[i + 1], block_szs[i + 1],
                     stride if j == 0 else 1, ks, expansion)
            for j in range(n_blocks)]))
    nf = block_szs[-1] * expansion
    head = nn.Sequential(
        ConcatPool1d(),
        nn.BatchNorm1d(2 * nf), nn.Dropout(ps_head / 2), nn.Linear(2 * nf, lin_ftrs),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(lin_ftrs), nn.Dropout(ps_head), nn.Linear(lin_ftrs, n_classes),
    )
    model = nn.Sequential(*stem, nn.MaxPool1d(3, stride=2, padding=1), *stages, head)
    model.apply(_init)
    return model


def _init(m):
    if isinstance(m, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


def xresnet1d101(n_classes, **kw):
    return xresnet1d([3, 4, 23, 3], n_classes, **kw)
