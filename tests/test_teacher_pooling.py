import copy

import pytest
import torch

from kdlocal.models.student import build_student
from kdlocal.train import local_step, setup_teacher, validate_config


def _cfg(kd):
    return {"mode": "local_kd", "local": {"heads": "all"}, "optim": {"lr": 0.1}, "epochs": 1,
            "teacher": {"allow_random": True, "name": "resnet50", "source": "torchvision", "amp": False},
            "kd": {**kd, "feature_map": {0: 0, 1: 1, 2: 2, 3: 3}}}


@pytest.mark.parametrize("kd", [{"hint": {"weight": 10.0, "scale": "var"}}, {"attention": {"weight": 1000.0}}])
def test_pooling_early_changes_memory_but_not_losses(kd):
    torch.manual_seed(0)
    cfg = _cfg(kd)
    student = build_student("resnet", 10)
    bn = {n: b.clone() for n, b in student.named_buffers()}
    loss_fn = validate_config(cfg, 4, 10).loss_fn
    teacher = setup_teacher(cfg, loss_fn, student, 10, "cifar10", 32, torch.device("cpu"))
    assert all(torch.equal(b, dict(student.named_buffers())[n]) for n, b in bn.items())     # the dummy batch left no trace
    assert student.training
    other = copy.deepcopy(student)
    x, y = torch.randn(2, 3, 32, 32), torch.tensor([1, 2])
    _, small = teacher(x)
    teacher.pool_to = {}
    _, full = teacher(x)
    assert [f.shape[-1] for f in small] == [32, 16, 8, 4] and [f.shape[-1] for f in full] == [56, 28, 14, 7]
    a = local_step(student, loss_fn, x, y, None, small)
    b = local_step(other, loss_fn, x, y, None, full)
    assert all(torch.equal(a[n], b[n]) for n in a)
    assert all(torch.equal(p.grad, q.grad) for p, q in zip(student.parameters(), other.parameters())
               if p.grad is not None)


def test_similarity_preserving_keeps_full_maps():
    cfg = _cfg({"sp": {"weight": 1.0}})
    student = build_student("resnet", 10)
    loss_fn = validate_config(cfg, 4, 10).loss_fn
    assert setup_teacher(cfg, loss_fn, student, 10, "cifar10", 32, torch.device("cpu")).pool_to == {}
