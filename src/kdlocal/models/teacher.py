"""Frozen pretrained teacher with forward hooks for intermediate features.

Supported:
  * torchvision ResNets ("resnet18", "resnet50", ...)      -> homogeneous (CNN->CNN)
  * timm ViTs ("vit_small_patch16_224", ...)               -> heterogeneous (ViT->CNN)

ViT token features (B, N, C) are reshaped to (B, C, h, w) so the same
HintProjector / hint loss can be used for both families.
"""
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torchvision


class Teacher(nn.Module):
    def __init__(self, model: nn.Module, feature_layers: List[str], is_vit: bool = False):
        super().__init__()
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.feature_layers = feature_layers
        self.is_vit = is_vit
        self._feats: Dict[str, torch.Tensor] = {}
        modules = dict(self.model.named_modules())
        for name in feature_layers:
            if name not in modules:
                raise KeyError(f"Teacher has no layer '{name}'. "
                               f"Examples: {list(modules)[:15]}")
            modules[name].register_forward_hook(self._hook(name))

    def _hook(self, name):
        def fn(_m, _inp, out):
            self._feats[name] = out
        return fn

    def train(self, mode: bool = True):  # teacher always stays in eval mode
        return super().train(False)

    def _to_map(self, f):
        if not self.is_vit or f.dim() != 3:
            return f
        n_prefix = getattr(self.model, "num_prefix_tokens", 1)
        f = f[:, n_prefix:]
        b, n, c = f.shape
        s = int(n ** 0.5)
        return f.transpose(1, 2).reshape(b, c, s, s)

    @torch.no_grad()
    def forward(self, x):
        """Returns (logits, [feature maps in order of `feature_layers`])."""
        self._feats.clear()
        logits = self.model(x)
        return logits, [self._to_map(self._feats[n]) for n in self.feature_layers]


def _cifar_resnet(name: str, num_classes: int):
    m = getattr(torchvision.models, name)(weights=None, num_classes=num_classes)
    # CIFAR stem: 3x3 conv, no maxpool (standard for 32x32 inputs)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


def build_teacher(name: str, num_classes: int, checkpoint: Optional[str] = None,
                  feature_layers: Optional[List[str]] = None) -> Teacher:
    """Build a teacher. For CIFAR you normally fine-tune first with
    `scripts/train_teacher.py` and pass the resulting checkpoint here."""
    if name.startswith("resnet"):
        model = _cifar_resnet(name, num_classes)
        default_layers = ["layer1", "layer2", "layer3", "layer4"]
        is_vit = False
    elif name.startswith("vit") or name.startswith("deit"):
        import timm
        model = timm.create_model(name, pretrained=checkpoint is None, num_classes=num_classes)
        depth = len(model.blocks)
        default_layers = [f"blocks.{i}" for i in
                          (depth // 4 - 1, depth // 2 - 1, 3 * depth // 4 - 1, depth - 1)]
        is_vit = True
    else:
        raise ValueError(f"Unknown teacher '{name}'")

    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state.get("model", state))
    return Teacher(model, feature_layers or default_layers, is_vit=is_vit)


def build_cifar_resnet(name: str, num_classes: int) -> nn.Module:
    """Exposed for train_teacher.py."""
    return _cifar_resnet(name, num_classes)
