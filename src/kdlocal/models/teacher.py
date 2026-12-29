"""Frozen teacher with forward hooks for intermediate features.

Sources:
  * "cifar":       CIFAR-stem torchvision ResNet trained from scratch     -> homogeneous (CNN->CNN)
  * "torchvision": ImageNet-pretrained torchvision model (ResNet, ViT, ...), fine-tuned on the target data
  * "timm":        timm model (optional dependency), e.g. a ViT          -> heterogeneous (ViT->CNN)

The teacher always receives the *student's* batch (normalised with the dataset statistics, 32x32);
`InputAdapter` re-normalises and resizes it for the teacher, so both see the same augmented crop.
ViT token features (B, N, C) are reshaped to (B, C, s, s) so every KD loss works on maps.
"""
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from ..data import STATS

IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class InputAdapter(nn.Module):
    """Maps a batch normalised with the *dataset* statistics (student view) to what the teacher
    expects: its own normalisation and its own input resolution. Teacher and student therefore
    always see the same augmented crop."""

    def __init__(self, data_stats, teacher_stats, image_size: int | None):
        super().__init__()
        (md, sd), (mt, st) = [[torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1) for v in s]
                              for s in (data_stats, teacher_stats)]
        self.register_buffer("scale", sd / st, persistent=False)
        self.register_buffer("shift", (md - mt) / st, persistent=False)
        self.image_size = image_size

    def forward(self, x):
        x = x * self.scale + self.shift
        s = self.image_size
        if s is not None and tuple(x.shape[-2:]) != (s, s):
            x = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
        return x


def _head_slot(model):
    """(parent module, attribute name) of the final classification Linear, or ValueError."""
    if isinstance(getattr(model, "fc", None), nn.Linear):                       # ResNet family
        return model, "fc"
    heads = getattr(model, "heads", None)
    if isinstance(getattr(heads, "head", None), nn.Linear):                     # torchvision ViT
        return heads, "head"
    if isinstance(getattr(model, "head", None), nn.Linear):                     # Swin / timm ViT
        return model, "head"
    clf = getattr(model, "classifier", None)
    if isinstance(clf, nn.Linear):
        return model, "classifier"
    if isinstance(clf, nn.Sequential) and len(clf) and isinstance(clf[-1], nn.Linear):
        return clf, str(len(clf) - 1)
    raise ValueError(f"cannot find the classification head of {type(model).__name__}; "
                     "supported: .fc, .heads.head, .head, .classifier (Linear or Sequential ending in Linear)")


def head_module(model) -> nn.Linear:
    """The final classification Linear (used by `train_teacher.py --linear-probe`)."""
    parent, attr = _head_slot(model)
    return getattr(parent, attr)


def replace_head(model, num_classes) -> None:
    """Replace the final classification Linear in place by a freshly initialised one."""
    parent, attr = _head_slot(model)
    old = getattr(parent, attr)
    setattr(parent, attr, nn.Linear(old.in_features, num_classes, bias=old.bias is not None))


def _quarters(n):
    return [n // 4 - 1, n // 2 - 1, 3 * n // 4 - 1, n - 1]


def default_feature_layers(model) -> list[str]:
    """Four stage outputs: ResNet layer1..4, or 4 evenly spaced transformer blocks."""
    if all(hasattr(model, f"layer{i}") for i in range(1, 5)):
        return [f"layer{i}" for i in range(1, 5)]
    if isinstance(model, torchvision.models.VisionTransformer):
        return [f"encoder.layers.encoder_layer_{i}" for i in _quarters(len(model.encoder.layers))]
    if isinstance(getattr(model, "blocks", None), nn.Sequential):                # timm ViT
        return [f"blocks.{i}" for i in _quarters(len(model.blocks))]
    raise ValueError(f"no default feature layers for {type(model).__name__}; "
                     "set teacher.feature_layers explicitly")


def _cifar_resnet(name: str, num_classes: int):
    """CIFAR ResNet (He et al. 2016 adapted to 32x32): 3x3 stride-1 stem conv, no max-pool."""
    m = getattr(torchvision.models, name)(weights=None, num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


def build_teacher_model(name, num_classes, source="torchvision", weights="DEFAULT",
                        image_size=None, data="cifar10"):
    """-> (model, adapter, meta). `weights=None`/"none" = random init (no download)."""
    if isinstance(weights, str) and weights.lower() == "none":
        weights = None
    if source == "cifar":
        if image_size is not None:
            raise ValueError("source='cifar' trains at the native 32x32 resolution; image_size must be None")
        model, stats = _cifar_resnet(name, num_classes), STATS[data]
    elif source == "torchvision":
        model = torchvision.models.get_model(name, weights=weights)
        replace_head(model, num_classes)
        stats, image_size = IMAGENET_STATS, image_size or 224
    elif source == "timm":
        import timm
        model = timm.create_model(name, pretrained=weights is not None, num_classes=num_classes)
        cfg = getattr(model, "pretrained_cfg", None) or {}
        stats = (tuple(cfg["mean"]), tuple(cfg["std"])) if "mean" in cfg and "std" in cfg else IMAGENET_STATS
        image_size = image_size or (cfg["input_size"][-1] if "input_size" in cfg else 224)
    else:
        raise ValueError(f"unknown teacher source '{source}' (torchvision | timm | cifar)")
    try:
        layers = default_feature_layers(model)
    except ValueError:
        layers = None  # must then be given explicitly via teacher.feature_layers
    meta = {"name": name, "source": source, "num_classes": num_classes, "image_size": image_size,
            "teacher_stats": [list(stats[0]), list(stats[1])], "data": data, "feature_layers": layers}
    return model, InputAdapter(STATS[data], stats, image_size), meta


class Teacher(nn.Module):
    """Frozen teacher. forward(x) -> (logits, feats): no grad, always eval mode."""

    def __init__(self, model, adapter, feature_layers, meta=None, amp=False):
        super().__init__()
        self.model, self.adapter = model.eval(), adapter.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.feature_layers, self.meta, self.amp = list(feature_layers), dict(meta or {}), amp
        self._feats = {}
        self.pool_to = {}      # layer name -> (H, W): keep only a map pooled to this size (see limit_sizes)
        modules = dict(self.model.named_modules())
        for name in self.feature_layers:
            if name not in modules:
                raise KeyError(f"teacher has no layer '{name}'; examples: {list(modules)[1:15]}")
            modules[name].register_forward_hook(self._hook(name))

    def _hook(self, name):
        def fn(_m, _inp, out):
            f = self._to_map(out).float()
            if name in self.pool_to:
                f = F.adaptive_avg_pool2d(f, self.pool_to[name])
            self._feats[name] = f
        return fn

    def limit_sizes(self, sizes):
        """Pool feature j to sizes[j] = (H, W) as soon as it is computed, never upwards (None = leave as is).

        hint_loss and attention_transfer pool the teacher map to the student's size anyway, so the loss is the
        same; the full-size maps (56x56 at 224 px input) are just not kept alive during the student step."""
        self.pool_to = {n: tuple(s) for n, s in zip(self.feature_layers, sizes) if s is not None}

    def train(self, mode=True):  # the teacher always stays in eval mode
        return super().train(False)

    def _to_map(self, f):
        if f.dim() == 4:
            return f
        if f.dim() != 3:
            raise ValueError(f"teacher feature of shape {tuple(f.shape)} is neither (B,C,H,W) nor (B,N,C)")
        f = f[:, getattr(self.model, "num_prefix_tokens", 1):]
        b, n, c = f.shape
        s = int(round(n ** 0.5))
        if s * s != n:
            raise ValueError(f"{n} patch tokens do not form a square grid")
        return f.transpose(1, 2).reshape(b, c, s, s)

    def forward(self, x):
        """x: student view. Returns float32 logits and one float32 (B,C,H,W) map per feature layer."""
        self._feats.clear()
        with torch.no_grad(), torch.autocast(device_type=x.device.type,
                                             enabled=self.amp and x.device.type == "cuda"):
            logits = self.model(self.adapter(x))
            feats = [self._feats[n] for n in self.feature_layers]
        self._feats.clear()
        return logits.float(), feats


def build_teacher(cfg: dict, num_classes: int, data: str) -> Teacher:
    """Teacher from the `teacher:` config section; refuses to silently use an untrained teacher."""
    ckpt = cfg.get("checkpoint")
    if ckpt:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        meta = state.get("meta") if isinstance(state, dict) else None
        if meta is None:
            raise ValueError(f"{ckpt} has no 'meta'; re-create it with scripts/train_teacher.py")
        if meta["num_classes"] != num_classes:
            raise ValueError(f"teacher checkpoint has {meta['num_classes']} classes, dataset has {num_classes}")
        for key in ("name", "source", "image_size"):
            if cfg.get(key) is not None and cfg[key] != meta[key]:
                raise ValueError(f"teacher.{key}={cfg[key]!r} contradicts the checkpoint ({meta[key]!r})")
        if meta["data"] != data:
            warnings.warn(f"teacher was trained on {meta['data']}, now used on {data}")
        model, _, _ = build_teacher_model(meta["name"], meta["num_classes"], meta["source"],
                                          weights=None, image_size=meta["image_size"], data=meta["data"])
        model.load_state_dict(state["model"], strict=True)
        # un-normalise with the statistics of the data the teacher receives now, re-normalise with the
        # statistics it was trained with (both taken from the checkpoint, not re-derived)
        adapter = InputAdapter(STATS[data], meta["teacher_stats"], meta["image_size"])
    elif cfg.get("allow_random"):
        warnings.warn("untrained teacher (teacher.allow_random=true): for tests / smoke runs only")
        model, adapter, meta = build_teacher_model(cfg["name"], num_classes, cfg.get("source", "torchvision"),
                                                   weights=None, image_size=cfg.get("image_size"), data=data)
    else:
        raise ValueError("teacher.checkpoint is required (create one with scripts/train_teacher.py); "
                         "set teacher.allow_random=true only for tests / smoke runs")
    layers = cfg.get("feature_layers")
    if layers is None:
        layers = meta["feature_layers"]
    if layers is None:
        raise ValueError(f"no default feature layers for teacher '{meta['name']}'; set teacher.feature_layers")
    return Teacher(model, adapter, layers, meta=meta, amp=cfg.get("amp", False))


@torch.no_grad()
def teacher_accuracy(teacher, loader, device) -> float:
    """Top-1 accuracy (%) of `teacher` on `loader` (the teacher is moved to `device`)."""
    teacher.to(device)
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        correct += (teacher(x)[0].argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / max(total, 1)
