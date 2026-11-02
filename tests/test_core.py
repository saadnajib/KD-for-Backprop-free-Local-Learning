import os

import pytest
import torch

from kdlocal.losses import LocalKDLoss, hint_loss, similarity_preserving, soft_kd
from kdlocal.models import build_student, build_teacher
from kdlocal.train import local_step, train
from kdlocal.utils import load_config

CFG = os.path.join(os.path.dirname(__file__), "..", "configs", "smoke.yaml")
SMALL = {"widths": [8, 16, 16, 32]}


def _grads(block):
    return [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in block.parameters()]


def test_gradient_isolation():
    """The local loss of block k must not produce gradients in blocks < k."""
    s = build_student("vgg", 10, 16, **SMALL)
    feats = s.forward_local(torch.randn(4, 3, 32, 32))
    s.blocks[2].aux_head(feats[2]).sum().backward()
    for k, b in enumerate(s.blocks):
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in b.body.parameters())
        assert has_grad == (k == 2), f"block {k}"


def test_training_step_is_isolated():
    """The real training path: each block's grads equal those from its own loss alone."""
    torch.manual_seed(0)
    s = build_student("vgg", 10, 16, **SMALL).eval()   # eval: BN deterministic across passes
    loss = LocalKDLoss({}).resolve(4)
    x, y = torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,))
    local_step(s, loss, x, y)
    full = [_grads(b) for b in s.blocks]
    for k in range(4):
        s.zero_grad(set_to_none=True)
        h = x
        with torch.no_grad():
            for b in s.blocks[:k]:
                h = b(h)
        out = s.blocks[k](h)
        loss(k, s.blocks[k], out, s.blocks[k].aux_head(out), y)[0].backward()
        for g_full, g_alone in zip(full[k], _grads(s.blocks[k])):
            assert torch.allclose(g_full, g_alone, atol=1e-6)


def test_sequential_freezes_earlier_blocks(tmp_path):
    cfg = load_config(CFG, ["mode=local", "schedule=sequential", f"out_dir={tmp_path}"])
    train(cfg)
    log = [__import__("json").loads(l) for l in open(tmp_path / "smoke" / "metrics.jsonl")]
    assert [r["active_block"] for r in log] == [0, 1, 2, 3]


@pytest.mark.parametrize("arch", ["vgg", "resnet"])
def test_hint_projector_matches_teacher(arch):
    s = build_student(arch, 10, 16)
    t = build_teacher("resnet18", 10)
    x = torch.randn(2, 3, 32, 32)
    _, tf = t(x)
    feats = s.forward_local(x)
    for k, (h, f) in enumerate(zip(feats, tf)):
        s.blocks[k].attach_hint_projector(f.shape[1], tuple(f.shape[-2:]))
        assert s.blocks[k].hint_proj(h).shape == f.shape


def test_losses_finite_and_zero_at_match():
    a = torch.randn(8, 10)
    assert soft_kd(a, a).abs() < 1e-5
    f = torch.randn(8, 4, 2, 2)
    assert hint_loss(f, f) < 1e-6
    assert similarity_preserving(f, torch.randn(8, 7, 3, 3)).isfinite()


def test_kd_replaces_ce_when_alpha_one():
    loss = LocalKDLoss({"alpha": 1.0, "logit_blocks": "all"}).resolve(4)
    s = build_student("vgg", 10, 16, **SMALL)
    h = s.blocks[0](torch.randn(4, 3, 32, 32))
    _, parts = loss(0, s.blocks[0], h, s.blocks[0].aux_head(h), torch.zeros(4, dtype=torch.long),
                    torch.randn(4, 10), None)
    assert parts["ce"] == 0.0 and "kd" in parts


@pytest.mark.parametrize("ov", [
    ["mode=e2e"],
    ["mode=local"],
    ["mode=local_kd"],
    ["mode=local_kd", "schedule=sequential", "student.arch=resnet", "student.kwargs={}"],
])
def test_smoke_train(tmp_path, ov):
    cfg = load_config(CFG, ov + [f"out_dir={tmp_path}"])
    if cfg["schedule"] == "sequential":
        cfg["data"]["batch_size"] = 64
    accs = train(cfg)
    assert len(accs) == 4
