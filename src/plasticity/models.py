"""Model constructors."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import resnet18


def _no_norm(num_features: int) -> nn.Module:
    return nn.Identity()


def resnet18_cifar(num_classes: int = 10, alpha: float = 1.0,
                   batch_norm: bool = True) -> nn.Module:
    """CIFAR-style ResNet18 with its weights initialised at scale ``alpha``.

    The stem is a 3x3 stride-1 conv (no bias) and the max-pool is removed; it gets the same
    init as torchvision's other convs (Kaiming normal, fan_out, ReLU). After that init, every Conv2d and Linear weight is
    multiplied by ``alpha``. Biases and BatchNorm parameters are left unchanged.
    ``batch_norm=False`` replaces every normalization layer with the identity.
    """
    model = resnet18(weights=None, num_classes=num_classes,
                     norm_layer=None if batch_norm else _no_norm)
    model.conv1 = nn.Conv2d(3, model.conv1.out_channels, kernel_size=3, stride=1,
                            padding=1, bias=False)
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    model.maxpool = nn.Identity()
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                m.weight.mul_(alpha)
    return model
