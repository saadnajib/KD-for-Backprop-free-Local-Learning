"""Block-wise student network trained with local (gradient-isolated) losses.

Each block owns:
  * `body`      - the layers that make up the final (inference) network
  * `aux_head`  - a small auxiliary classifier producing local logits
                  (Nøkland & Eidnes 2019; Belilovsky et al. 2020). It is also the
                  exit branch used for logit-space distillation (OFA-KD, Hao et al. 2023).
  * `hint_proj` - optional 1x1-conv + BN regressor mapping the block output to the
                  teacher's channel count (FitNets, Romero et al. 2015). Attached by
                  `attach_hint_projector` once teacher shapes are known; it keeps the
                  student's spatial size (the hint loss aligns resolutions).
  * `sim_head`  - optional 3x3 conv for the "sim" loss (Nøkland & Eidnes 2019),
                  attached by `attach_sim_head`.

`LocalStudent.forward_features(x, detach=True)` (alias `forward_local`) detaches the
input of every block, so the loss of block k only updates block k (and its heads):
no end-to-end backprop. With `detach=False` the same call serves end-to-end training.
`count_params` separates the inference network (bodies + last aux head) from all
parameters used during training.
"""
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class AuxHead(nn.Module):
    """Auxiliary classifier: conv -> adaptive pool -> MLP (DGL-style, Belilovsky et al. 2020)."""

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
    """FitNets regressor (Romero et al. 2015): 1x1 conv + BN, (B,Cs,Hs,Ws) -> (B,Ct,Hs,Ws).

    Deviation from FitNets: a 1x1 conv instead of a larger conv regressor, plus BN;
    spatial alignment to the teacher map is left to the loss.
    """

    def __init__(self, cin, cout):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return self.proj(x)


class LocalBlock(nn.Module):
    def __init__(self, body: nn.Module, out_channels: int, num_classes: int,
                 aux_hidden: int = 256):
        super().__init__()
        self.body = body
        self.out_channels = out_channels
        self.aux_head = AuxHead(out_channels, num_classes, aux_hidden)
        self.hint_proj: Optional[HintProjector] = None
        self.sim_head: Optional[nn.Conv2d] = None

    def attach_hint_projector(self, teacher_channels: int):
        self.hint_proj = HintProjector(self.out_channels, teacher_channels)

    def attach_sim_head(self):
        """Sim-loss sub-network of Nøkland & Eidnes 2019: one 3x3 conv, shape-preserving."""
        c = self.out_channels
        self.sim_head = nn.Conv2d(c, c, 3, 1, 1, bias=False)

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

    def forward_features(self, x, detach: bool = False) -> List[torch.Tensor]:
        """Per-block outputs. `detach=True` detaches each block's input (gradient isolation)."""
        feats = []
        for b in self.blocks:
            x = b(x.detach() if detach else x)
            feats.append(x)
        return feats

    def forward_local(self, x) -> List[torch.Tensor]:
        """Gradient-isolated forward: alias for `forward_features(x, detach=True)`."""
        return self.forward_features(x, detach=True)

    def forward_all_heads(self, x):
        """Logits of every aux head (for per-depth accuracy curves)."""
        out = []
        for b in self.blocks:
            x = b(x)
            out.append(b.aux_head(x))
        return out


def count_params(student: LocalStudent) -> Dict[str, int]:
    """inference = all block bodies + the last aux head; training = every registered parameter."""
    inference = sum(p.numel() for b in student.blocks for p in b.body.parameters())
    inference += sum(p.numel() for p in student.blocks[-1].aux_head.parameters())
    training = sum(p.numel() for p in student.parameters())
    return {"inference": inference, "training": training}


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #
def vgg_blocks(widths=(128, 256, 256, 512), pool_after=(False, True, True, True), layers_per_block=1):
    """VGG-like stack of 3x3 conv layers (+ optional maxpool after a layer), grouped into local blocks.

    `widths` / `pool_after` describe the layers; `layers_per_block` consecutive layers form one
    gradient-isolated block. The same network can therefore be split into different numbers of
    blocks (8 layers: layers_per_block 1 / 2 / 4 -> 8 / 4 / 2 blocks), which separates the effect
    of the number of blocks from the effect of depth. Default: 4 layers, one per block, with block
    outputs at 32, 16, 8, 4 spatial resolution.
    """
    if len(widths) != len(pool_after):
        raise ValueError("widths and pool_after must have the same length")
    if layers_per_block < 1 or len(widths) % layers_per_block:
        raise ValueError(f"layers_per_block={layers_per_block} must divide the {len(widths)} layers")
    layers, cin = [], 3
    for w, p in zip(widths, pool_after):
        layers.append(nn.Sequential(conv_bn_relu(cin, w), *([nn.MaxPool2d(2)] if p else [])))
        cin = w
    n = layers_per_block
    return [(nn.Sequential(*layers[i:i + n]), widths[i + n - 1]) for i in range(0, len(layers), n)]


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
    """ResNet-18-ish (He et al. 2016, CIFAR stem) split into 4 local blocks (one stage each)."""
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
    if arch not in ARCHS:
        raise KeyError(f"unknown student arch {arch!r}; available: {sorted(ARCHS)}")
    bodies = ARCHS[arch](**kwargs)
    return LocalStudent([LocalBlock(b, c, num_classes, aux_hidden) for b, c in bodies])
