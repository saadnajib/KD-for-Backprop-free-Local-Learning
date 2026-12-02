import importlib.util
import json
import os
import warnings

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from kdlocal.data import STATS, get_loaders
from kdlocal.models.teacher import (IMAGENET_STATS, InputAdapter, Teacher, build_teacher,
                                    build_teacher_model, default_feature_layers, replace_head,
                                    teacher_accuracy)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _script():
    spec = importlib.util.spec_from_file_location("train_teacher", os.path.join(ROOT, "scripts", "train_teacher.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_vit(num_classes=1000):
    return torchvision.models.VisionTransformer(image_size=32, patch_size=8, num_layers=4, num_heads=2,
                                                hidden_dim=32, mlp_dim=64, num_classes=num_classes)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    out = tmp_path_factory.mktemp("ckpt")
    return _script().main(["--arch", "resnet18", "--source", "cifar", "--weights", "none", "--dataset", "fake",
                           "--epochs", "1", "--batch-size", "32", "--num-workers", "0", "--out", str(out)])


# ---------------------------------------------------------------- InputAdapter
def test_adapter_matches_manual_renormalisation():
    x = torch.randn(4, 3, 32, 32)
    (md, sd), (mt, st) = [[torch.tensor(v).view(1, 3, 1, 1) for v in s] for s in (STATS["cifar10"], IMAGENET_STATS)]
    expected = ((x * sd + md) - mt) / st
    out = InputAdapter(STATS["cifar10"], IMAGENET_STATS, None)(x)
    assert torch.allclose(out, expected, atol=1e-5)
    assert len(InputAdapter(STATS["cifar10"], IMAGENET_STATS, None).state_dict()) == 0  # non-persistent


def test_adapter_resizes_and_identity():
    x = torch.randn(2, 3, 32, 32)
    assert InputAdapter(STATS["cifar10"], IMAGENET_STATS, 64)(x).shape == (2, 3, 64, 64)
    assert torch.allclose(InputAdapter(STATS["cifar10"], STATS["cifar10"], None)(x), x, atol=1e-6)
    same = InputAdapter(STATS["cifar10"], STATS["cifar10"], 64)(x)
    assert torch.allclose(same, F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False), atol=1e-6)


# ---------------------------------------------------------------- replace_head / default_feature_layers
def test_replace_head():
    r = torchvision.models.resnet18(weights=None)
    replace_head(r, 7)
    assert r.fc.out_features == 7 and r.eval()(torch.randn(1, 3, 32, 32)).shape == (1, 7)
    v = _tiny_vit()
    replace_head(v, 7)
    assert v.heads.head.out_features == 7 and v(torch.randn(1, 3, 32, 32)).shape == (1, 7)
    m = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    m.classifier = nn.Sequential(nn.Dropout(), nn.Linear(4, 3))
    replace_head(m, 7)
    assert m.classifier[-1].out_features == 7
    with pytest.raises(ValueError):
        replace_head(nn.Sequential(nn.Conv2d(3, 3, 1)), 7)


def test_default_feature_layers():
    assert default_feature_layers(torchvision.models.resnet18(weights=None)) == [f"layer{i}" for i in range(1, 5)]
    assert default_feature_layers(_tiny_vit()) == [f"encoder.layers.encoder_layer_{i}" for i in range(4)]
    with pytest.raises(ValueError):
        default_feature_layers(nn.Conv2d(3, 3, 1))


# ---------------------------------------------------------------- Teacher
def test_teacher_vit_tokens_to_maps():
    vit = _tiny_vit(10)
    t = Teacher(vit, InputAdapter(STATS["fake"], IMAGENET_STATS, 32), default_feature_layers(vit))
    x = torch.randn(3, 3, 32, 32, requires_grad=True)
    logits, feats = t(x)
    assert logits.shape == (3, 10) and logits.dtype == torch.float32
    assert len(feats) == 4 and all(f.shape == (3, 32, 4, 4) and f.dtype == torch.float32 for f in feats)
    assert logits.grad_fn is None and all(f.grad_fn is None for f in feats)
    assert not any(p.requires_grad for p in t.parameters())
    t.train()
    assert not t.training and not t.model.training
    assert Teacher(vit, nn.Identity(), [])(x)[1] == []
    with pytest.raises(KeyError):
        Teacher(_tiny_vit(), nn.Identity(), ["nope"])


def test_build_cifar_teacher_model():
    model, adapter, meta = build_teacher_model("resnet18", 10, source="cifar", data="fake")
    t = Teacher(model, adapter, meta["feature_layers"], meta)
    _, feats = t(torch.randn(2, 3, 32, 32))
    assert [tuple(f.shape[1:]) for f in feats] == [(64, 32, 32), (128, 16, 16), (256, 8, 8), (512, 4, 4)]
    assert json.loads(json.dumps(meta)) == meta
    assert meta["image_size"] is None and meta["teacher_stats"] == [list(m) for m in STATS["fake"]]


def test_build_torchvision_teacher_model_resizes():
    model, adapter, meta = build_teacher_model("resnet18", 10, source="torchvision", weights=None, image_size=64)
    x = torch.randn(2, 3, 32, 32)
    assert adapter(x).shape == (2, 3, 64, 64)
    logits, feats = Teacher(model, adapter, meta["feature_layers"])(x)
    assert logits.shape == (2, 10) and feats[-1].shape == (2, 512, 2, 2)
    assert meta["image_size"] == 64 and meta["teacher_stats"] == [list(m) for m in IMAGENET_STATS]
    _, _, meta2 = build_teacher_model("resnet18", 10, source="torchvision", weights="none")
    assert meta2["image_size"] == 224


# ---------------------------------------------------------------- train_teacher.py + build_teacher
def test_train_script_and_rebuild(ckpt):
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert {"model", "meta", "test_acc"} <= set(state) and state["epochs"] == 1
    t = build_teacher({"checkpoint": ckpt}, 10, "fake")
    assert isinstance(t, Teacher) and t.meta == state["meta"]
    assert all(torch.equal(v, state["model"][k]) for k, v in t.model.state_dict().items())
    _, test_loader, _ = get_loaders("fake", batch_size=64, num_workers=0, test_subset=64)
    acc = teacher_accuracy(t, test_loader, torch.device("cpu"))
    assert isinstance(acc, float) and 0.0 <= acc <= 100.0
    assert build_teacher({"checkpoint": ckpt, "feature_layers": []}, 10, "fake")(torch.zeros(2, 3, 32, 32))[1] == []


def test_linear_probe_only_changes_head(tmp_path):
    common = ["--arch", "resnet18", "--source", "cifar", "--weights", "none", "--dataset", "fake", "--epochs", "1",
              "--batch-size", "32", "--num-workers", "0", "--train-subset", "64", "--test-subset", "32"]
    torch.manual_seed(0)  # main() seeds itself with --seed 0, so the initial weights are reproducible
    init, _, _ = build_teacher_model("resnet18", 10, source="cifar", data="fake")
    before = init.state_dict()
    after = torch.load(_script().main(common + ["--linear-probe", "--out", str(tmp_path)]), weights_only=True)["model"]
    for k, v in before.items():
        if k.startswith("fc."):
            assert not torch.equal(v, after[k]), k
        else:
            assert torch.equal(v, after[k]), k


def test_build_teacher_errors(ckpt, tmp_path):
    with pytest.raises(ValueError, match="train_teacher.py"):
        build_teacher({"name": "resnet18", "source": "cifar"}, 10, "fake")
    with pytest.raises(ValueError):
        build_teacher({"checkpoint": ckpt}, 100, "fake")
    for bad in ({"name": "resnet34"}, {"source": "torchvision"}, {"image_size": 224}):
        with pytest.raises(ValueError):
            build_teacher({"checkpoint": ckpt, **bad}, 10, "fake")
    build_teacher({"checkpoint": ckpt, "name": "resnet18", "source": "cifar", "image_size": None}, 10, "fake")
    no_meta = tmp_path / "no_meta.pt"
    torch.save({"model": torch.load(ckpt, weights_only=True)["model"]}, no_meta)
    with pytest.raises(ValueError, match="train_teacher.py"):
        build_teacher({"checkpoint": str(no_meta)}, 10, "fake")
    with pytest.warns(UserWarning, match="trained on fake"):
        build_teacher({"checkpoint": ckpt}, 10, "cifar10")


def test_build_teacher_allow_random():
    with pytest.warns(UserWarning, match="untrained teacher"):
        t = build_teacher({"allow_random": True, "name": "resnet18", "source": "cifar"}, 10, "fake")
    logits, feats = t(torch.randn(2, 3, 32, 32))
    assert logits.shape == (2, 10) and len(feats) == 4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = build_teacher({"allow_random": True, "name": "resnet18", "source": "torchvision", "image_size": 64,
                           "feature_layers": ["layer2"]}, 10, "fake")
    assert t(torch.randn(2, 3, 32, 32))[1][0].shape == (2, 128, 8, 8)
