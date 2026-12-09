import pytest
import torch
import torch.nn.functional as F

from kdlocal.models.student import HintProjector, LocalStudent, build_student, count_params

SMALL = {"vgg": {"widths": [8, 16, 16, 32]}, "resnet": {"widths": [8, 16, 16, 32]}}


def small(arch, num_classes=10):
    torch.manual_seed(0)
    return build_student(arch, num_classes, aux_hidden=16, **SMALL[arch])


def batch(b=2):
    g = torch.Generator().manual_seed(0)
    return torch.randn(b, 3, 32, 32, generator=g), torch.randint(0, 10, (b,), generator=g)


def body_has_grad(block):
    return any(p.grad is not None and p.grad.abs().sum() > 0 for p in block.body.parameters())


@pytest.mark.parametrize("arch", ["vgg", "resnet"])
def test_gradient_isolation_every_block(arch):
    s = small(arch)
    x, y = batch(4)
    for k in range(len(s.blocks)):
        s.zero_grad(set_to_none=True)
        feats = s.forward_features(x, detach=True)
        F.cross_entropy(s.blocks[k].aux_head(feats[k]), y).backward()
        assert [body_has_grad(b) for b in s.blocks] == [i == k for i in range(len(s.blocks))]


@pytest.mark.parametrize("arch", ["vgg", "resnet"])
def test_no_detach_reaches_first_block(arch):
    s = small(arch)
    x, y = batch(4)
    feats = s.forward_features(x, detach=False)
    F.cross_entropy(s.blocks[-1].aux_head(feats[-1]), y).backward()
    assert all(body_has_grad(b) for b in s.blocks)


@pytest.mark.parametrize("arch", ["vgg", "resnet"])
def test_forward_aliases_agree(arch):
    s = small(arch).eval()
    x, _ = batch()
    with torch.no_grad():
        for a, b in zip(s.forward_local(x), s.forward_features(x, detach=True)):
            torch.testing.assert_close(a, b)
        for a, b in zip(s.forward_features(x), s.forward_features(x, detach=True)):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(s(x), s.forward_all_heads(x)[-1])


@pytest.mark.parametrize("arch,channels", [("vgg", [128, 256, 256, 512]),
                                           ("resnet", [64, 128, 256, 512])])
def test_default_shapes(arch, channels):
    torch.manual_seed(0)
    s = build_student(arch, 10).eval()
    x, _ = batch()
    with torch.no_grad():
        feats = s.forward_features(x)
        heads = s.forward_all_heads(x)
    assert [tuple(f.shape) for f in feats] == [(2, c, h, h) for c, h in zip(channels, [32, 16, 8, 4])]
    assert [b.out_channels for b in s.blocks] == channels
    assert all(tuple(h.shape) == (2, 10) for h in heads) and len(heads) == 4


def test_hint_projector_shape():
    p = HintProjector(16, 40)
    assert tuple(p(torch.randn(2, 16, 8, 6)).shape) == (2, 40, 8, 6)


def test_attach_hint_projector_and_sim_head():
    s = small("vgg")
    blk = s.blocks[1]
    assert blk.hint_proj is None and blk.sim_head is None
    n0 = len(list(s.parameters()))
    blk.attach_hint_projector(24)
    ids = {id(p) for p in s.parameters()}
    assert all(id(p) in ids for p in blk.hint_proj.parameters())
    blk.attach_sim_head()
    ids = {id(p) for p in s.parameters()}
    assert all(id(p) in ids for p in blk.sim_head.parameters())
    assert len(list(s.parameters())) > n0 + 1
    x, _ = batch()
    h = s.forward_features(x)[1]
    assert tuple(blk.hint_proj(h).shape) == (2, 24, *h.shape[-2:])
    assert blk.sim_head(h).shape == h.shape


def test_count_params():
    s = small("resnet")
    c = count_params(s)
    manual = sum(p.numel() for b in s.blocks for p in b.body.parameters())
    manual += sum(p.numel() for p in s.blocks[-1].aux_head.parameters())
    assert c["inference"] == manual
    assert c["training"] == sum(p.numel() for p in s.parameters())
    assert c["inference"] < c["training"]
    s.blocks[0].attach_hint_projector(32)
    c1 = count_params(s)
    assert c1["inference"] == c["inference"] and c1["training"] > c["training"]
    s.blocks[2].attach_sim_head()
    c2 = count_params(s)
    assert c2["inference"] == c["inference"] and c2["training"] > c1["training"]


def test_build_student_custom_and_unknown():
    s = build_student("vgg", 100, aux_hidden=32, widths=[8, 16, 16, 32])
    assert isinstance(s, LocalStudent)
    assert [b.out_channels for b in s.blocks] == [8, 16, 16, 32]
    x, _ = batch()
    assert tuple(s.eval()(x).shape) == (2, 100)
    with pytest.raises((KeyError, ValueError)):
        build_student("transformer", 10)


def test_same_vgg_network_split_into_different_numbers_of_blocks():
    from kdlocal.models.student import count_params
    widths = [16, 16, 32, 32, 64, 64, 64, 64]
    pools = [False, False, True, False, True, False, True, False]
    x = torch.randn(2, 3, 32, 32)
    bodies = {}
    for lpb, k in ((1, 8), (2, 4), (4, 2)):
        s = build_student("vgg", 10, 16, widths=widths, pool_after=pools, layers_per_block=lpb)
        assert len(s.blocks) == k
        feats = s.forward_features(x)
        assert feats[-1].shape == (2, 64, 4, 4)
        bodies[k] = sum(p.numel() for b in s.blocks for p in b.body.parameters())
        assert count_params(s)["inference"] > bodies[k]
    assert bodies[8] == bodies[4] == bodies[2]          # identical network, only the split differs
    with pytest.raises(ValueError):
        build_student("vgg", 10, 16, widths=widths, pool_after=pools, layers_per_block=3)
