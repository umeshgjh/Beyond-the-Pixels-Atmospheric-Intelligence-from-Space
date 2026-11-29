"""Small from-scratch ResNet-style CNN for multi-target regression on 26-channel chip tensors.

No pretrained weights: ImageNet RGB weights would require discarding or arbitrarily mapping 11 of
the 14 source channels. Global average AND max pooling are concatenated, because some targets
(e.g. t_firms) may depend on small, intense SWIR features that average pooling dilutes.
"""

from __future__ import annotations

import torch
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.short = (nn.Identity() if stride == 1 and cin == cout else
                      nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                    nn.BatchNorm2d(cout)))

    def forward(self, x):
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + self.short(x))


class ChipCNN(nn.Module):
    def __init__(self, in_channels: int, n_targets: int = 5,
                 widths: tuple[int, ...] = (32, 64, 128, 256), blocks_per_stage: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        w0 = widths[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, w0, 3, 2, 1, bias=False), nn.BatchNorm2d(w0),
            nn.ReLU(inplace=True),
            nn.Conv2d(w0, w0, 3, 1, 1, bias=False), nn.BatchNorm2d(w0), nn.ReLU(inplace=True))
        layers, cin = [], w0
        for i, w in enumerate(widths):
            for b in range(blocks_per_stage):
                layers.append(BasicBlock(cin, w, stride=2 if b == 0 and i > 0 else 1))
                cin = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * cin, n_targets))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        for blk in self.body:  # zero-init last BN in each residual branch (stabilises training)
            nn.init.zeros_(blk.bn2.weight)

    def forward(self, x):
        f = self.body(self.stem(x))
        # mean/amax instead of adaptive pooling: deterministic backward on CUDA
        pooled = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)
        return self.head(pooled)


def masked_mse(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean over targets of the per-target MSE on labelled entries (NaN = missing).

    Each target is averaged over its own labelled rows, so a target missing in most rows (t_ch4)
    is not down-weighted relative to the metric; targets with no label in the batch are skipped.
    """
    mask = ~torch.isnan(y)
    diff2 = torch.where(mask, (pred.float() - torch.nan_to_num(y)) ** 2, torch.zeros_like(pred.float()))
    n = mask.sum(dim=0)
    has = n > 0
    if not has.any():
        return pred.sum() * 0.0
    per_target = diff2.sum(dim=0)[has] / n[has]
    return per_target.mean()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
