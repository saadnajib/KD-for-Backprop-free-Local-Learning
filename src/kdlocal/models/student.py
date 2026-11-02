"""Block-wise student network trained with local (gradient-isolated) losses.

Each block owns:
  * `body`     - the actual layers that are part of the final network
  * `aux_head` - a small auxiliary classifier producing local logits
                 (Nøkland & Eidnes 2019; Belilovsky et al. 2020)
  * `hint_proj`- optional 1x1-conv projector that maps the block output to a
                 teacher feature map (FitNets-style hints). Created lazily by
                 `attach_hint_projector` once teacher shapes are known.

Gradient isolation: `LocalStudent.forward_local` detaches the input of each
block, so the loss of block k only updates block k's parameters. There is no
end-to-end backprop through the network.
"""
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class AuxHead(nn.Module):
    """Auxiliary classifier: conv -> adaptive pool -> MLP (DGL-style)."""

    def __init__(self, cin, num_classes, hidden=256, pool=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cin, 3, 1, 1, bias=False), nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(pool), nn.Flatten(),
            nn.Linear(cin * pool * pool, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.net(x)


class HintProjector(nn.Module):
    """Maps student features (B,Cs,Hs,Ws) to teacher feature shape (B,Ct,Ht,Wt)."""

    def __init__(self, cin, cout, out_hw):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.out_hw = out_hw

    def forward(self, x):
        x = self.proj(x)
        if x.shape[-2:] != tuple(self.out_hw):
            x = F.adaptive_avg_pool2d(x, self.out_hw)
        return x


class LocalBlock(nn.Module):
    def __init__(self, body: nn.Module, out_channels: int, num_classes: int,
                 aux_hidden: int = 256):
        super().__init__()
        self.body = body
        self.out_channels = out_channels
        self.aux_head = AuxHead(out_channels, num_classes, aux_hidden)
        self.hint_proj: Optional[HintProjector] = None

    def attach_hint_projector(self, teacher_channels: int, teacher_hw):
        self.hint_proj = HintProjector(self.out_channels, teacher_channels, teacher_hw)

    def forward(self, x):
        return self.body(x)


class LocalStudent(nn.Module):
    def __init__(self, blocks: List[LocalBlock]):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        """Plain inference: returns logits of the LAST block's aux head."""
        for b in self.blocks:
            x = b(x)
        return self.blocks[-1].aux_head(x)

    def forward_local(self, x):
        """Gradient-isolated forward. Returns per-block features.

        The input to block k is detached, so backprop from block k's local
        loss stops at block k.
        """
        feats = []
        for b in self.blocks:
            x = b(x.detach())
            feats.append(x)
        return feats

    def forward_all_heads(self, x):
        """Logits of every aux head (for per-depth accuracy curves)."""
        out = []
        for b in self.blocks:
            x = b(x)
            out.append(b.aux_head(x))
        return out


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #
def vgg_blocks(widths=(128, 256, 256, 512), pool_after=(False, True, True, True)):
    """VGG-like stack: one 3x3 conv (+ optional maxpool) per local block.

    Default gives a 4-block net with 32->32->16->8->4 spatial resolution.
    """
    bodies, cin = [], 3
    for w, p in zip(widths, pool_after):
        layers = [conv_bn_relu(cin, w)]
        if p:
            layers.append(nn.MaxPool2d(2))
        bodies.append((nn.Sequential(*layers), w))
        cin = w
    return bodies


class BasicResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.short = (nn.Identity() if stride == 1 and cin == cout else
                      nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)))

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(out)) + self.short(x))


def resnet_blocks(widths=(64, 128, 256, 512), strides=(1, 2, 2, 2), stem=True):
    """ResNet-18-ish split into 4 local blocks (one stage each)."""
    bodies, cin = [], 64
    for i, (w, s) in enumerate(zip(widths, strides)):
        layers = []
        if i == 0 and stem:
            layers.append(conv_bn_relu(3, 64))
        layers += [BasicResBlock(cin, w, s), BasicResBlock(w, w, 1)]
        bodies.append((nn.Sequential(*layers), w))
        cin = w
    return bodies


ARCHS = {"vgg": vgg_blocks, "resnet": resnet_blocks}


def build_student(arch: str, num_classes: int, aux_hidden: int = 256, **kwargs) -> LocalStudent:
    bodies = ARCHS[arch](**kwargs)
    return LocalStudent([LocalBlock(b, c, num_classes, aux_hidden) for b, c in bodies])
