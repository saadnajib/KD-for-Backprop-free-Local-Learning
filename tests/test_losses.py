"""Loss tests: each function is checked against a literal re-statement of its reference code."""
import pytest
import torch
import torch.nn.functional as F

from kdlocal.losses import (LocalKDLoss, align_spatial, attention_map, attention_transfer, hint_loss,
                            label_similarity_loss, ofa_loss, similarity_matrix, similarity_preserving,
                            soft_kd)
from kdlocal.models import build_student

torch.manual_seed(0)


# --------------------------------------------------------------------------- logits
def test_soft_kd_matches_repdistiller_and_is_zero_at_match():
    s, t, T = torch.randn(8, 10), torch.randn(8, 10), 4.0
    ref = F.kl_div(F.log_softmax(s / T, dim=1), F.softmax(t / T, dim=1), reduction="sum") * T ** 2 / s.shape[0]
    assert torch.allclose(soft_kd(s, t, T), ref, atol=1e-6)
    assert soft_kd(s, s, T).abs() < 1e-6


def _ofa_official(logits_student, logits_teacher, target_mask, eps, temperature=1.):
    # verbatim from the official OFAKD repository (distillers/ofa.py)
    pred_student = F.softmax(logits_student / temperature, dim=1)
    pred_teacher = F.softmax(logits_teacher / temperature, dim=1)
    prod = (pred_teacher + target_mask) ** eps
    loss = torch.sum(- (prod - target_mask) * torch.log(pred_student), dim=-1)
    return loss.mean()


@pytest.mark.parametrize("gamma,T", [(1.0, 1.0), (1.5, 1.0), (2.0, 2.0)])
def test_ofa_code_variant_equals_official_code(gamma, T):
    s, t, y = torch.randn(16, 10).double(), torch.randn(16, 10).double(), torch.randint(0, 10, (16,))
    ref = _ofa_official(s, t, F.one_hot(y, 10).double(), gamma, T)
    assert torch.allclose(ofa_loss(s, t, y, gamma, T, "code"), ref, atol=1e-10)


def test_ofa_gamma_one_is_soft_cross_entropy_with_kd_gradient():
    s = torch.randn(16, 10, dtype=torch.double, requires_grad=True)
    t, y = torch.randn(16, 10).double(), torch.randint(0, 10, (16,))
    pt = F.softmax(t, dim=1)
    soft_ce = -(pt * F.log_softmax(s, dim=1)).sum(1).mean()
    assert torch.allclose(ofa_loss(s, t, y, 1.0, 1.0, "code"), soft_ce, atol=1e-10)
    g_ofa, = torch.autograd.grad(ofa_loss(s, t, y, 1.0, 1.0, "code"), s)
    g_kd, = torch.autograd.grad(soft_kd(s, t, 1.0), s)
    assert torch.allclose(g_ofa, g_kd, atol=1e-10)
    # paper Eq. (6) at gamma = 1 is hard-label CE + soft cross-entropy
    paper = ofa_loss(s, t, y, 1.0, 1.0, "paper")
    assert torch.allclose(paper, F.cross_entropy(s, y) + soft_ce, atol=1e-10)


def test_ofa_paper_variant_is_eq6_and_bad_arguments_raise():
    s, t, y, g = torch.randn(8, 5).double(), torch.randn(8, 5).double(), torch.randint(0, 5, (8,)), 1.4
    ps, pt = F.softmax(s, 1), F.softmax(t, 1)
    idx = torch.arange(8)
    target = -((1 + pt[idx, y]) ** g) * torch.log(ps[idx, y])
    mask = F.one_hot(y, 5).bool()
    others = -(pt * torch.log(ps)).masked_fill(mask, 0).sum(1)
    assert torch.allclose(ofa_loss(s, t, y, g, 1.0, "paper"), (target + others).mean(), atol=1e-10)
    with pytest.raises(ValueError):
        ofa_loss(s, t, y, 0.5)
    with pytest.raises(ValueError):
        ofa_loss(s, t, y, 1.0, 1.0, "nope")


# --------------------------------------------------------------------------- features
def test_align_spatial_pools_the_larger_map():
    a, b = torch.randn(2, 4, 8, 8), torch.randn(2, 6, 4, 4)
    a2, b2 = align_spatial(a, b)
    assert a2.shape == (2, 4, 4, 4) and torch.equal(b2, b)
    assert torch.allclose(a2, F.adaptive_avg_pool2d(a, 4))
    b3, a3 = align_spatial(b, a)
    assert a3.shape == (2, 4, 4, 4) and torch.equal(b3, b)
    same_a, same_b = align_spatial(a, a)
    assert same_a is a and same_b is a


def test_hint_loss_is_plain_mse_and_handles_spatial_mismatch():
    s, t = torch.randn(4, 6, 8, 8), torch.randn(4, 6, 8, 8)
    assert torch.allclose(hint_loss(s, t), F.mse_loss(s, t))
    assert hint_loss(s, s) == 0
    t_small = torch.randn(4, 6, 4, 4)
    assert torch.allclose(hint_loss(s, t_small), F.mse_loss(F.adaptive_avg_pool2d(s, 4), t_small))
    with pytest.raises(ValueError):
        hint_loss(s, torch.randn(4, 7, 8, 8))
    scaled = hint_loss(s, t, scale="var")
    assert torch.allclose(scaled, F.mse_loss(s, t) / t.var())
    assert torch.allclose(hint_loss(10 * s, 10 * t, scale="var"), scaled, atol=1e-5)      # scale-free
    const = t.mean().expand_as(t)
    assert torch.allclose(hint_loss(const, t, scale="var"), torch.tensor(1.0), atol=1e-2)  # nothing explained
    with pytest.raises(ValueError):
        hint_loss(s, t, scale="l2")


def _at_repdistiller(f_s, f_t, p=2):
    # RepDistiller distiller_zoo/AT.py (at_loss / at)
    s_H, t_H = f_s.shape[2], f_t.shape[2]
    if s_H > t_H:
        f_s = F.adaptive_avg_pool2d(f_s, (t_H, t_H))
    elif s_H < t_H:
        f_t = F.adaptive_avg_pool2d(f_t, (s_H, s_H))

    def at(f):
        return F.normalize(f.pow(p).mean(1).view(f.size(0), -1))
    return (at(f_s) - at(f_t)).pow(2).mean()


def test_attention_transfer_matches_repdistiller_and_ignores_sign_and_channels():
    s, t = torch.randn(4, 8, 8, 8), torch.randn(4, 20, 4, 4)       # different channels AND sizes
    assert torch.allclose(attention_transfer(s, t), _at_repdistiller(s, t), atol=1e-7)
    assert torch.allclose(attention_transfer(t, s), _at_repdistiller(t, s), atol=1e-7)
    assert attention_transfer(s, s) == 0
    a = attention_map(s)
    assert a.shape == (4, 64) and torch.allclose(a.norm(dim=1), torch.ones(4), atol=1e-5)
    assert torch.allclose(attention_map(-s), a)                    # sign is discarded
    assert torch.allclose(attention_map(-s, p=3), attention_map(s, p=3))


def _sp_repdistiller(f_s, f_t):
    # RepDistiller distiller_zoo/SP.py (similarity_loss)
    bsz = f_s.shape[0]
    f_s, f_t = f_s.view(bsz, -1), f_t.view(bsz, -1)
    G_s = torch.nn.functional.normalize(torch.mm(f_s, torch.t(f_s)))
    G_t = torch.nn.functional.normalize(torch.mm(f_t, torch.t(f_t)))
    G_diff = G_t - G_s
    return (G_diff * G_diff).view(-1, 1).sum(0) / (bsz * bsz)


def test_similarity_preserving_matches_repdistiller():
    s, t = torch.randn(8, 4, 5, 5), torch.randn(8, 7, 3, 3)        # any shapes
    assert torch.allclose(similarity_preserving(s, t), _sp_repdistiller(s, t).squeeze(), atol=1e-7)
    assert similarity_preserving(s, s) == 0
    assert similarity_preserving(s, t) <= 4 / 8 + 1e-6             # unit-norm rows bound the loss by 4/b


# --------------------------------------------------------------------------- Nøkland sim loss
def _similarity_matrix_official(x):
    # anokland/local-loss train.py (default: no_similarity_std = False)
    if x.dim() == 4:
        if x.size(1) > 3 and x.size(2) > 1:
            z = x.view(x.size(0), x.size(1), -1)
            x = z.std(dim=2)
        else:
            x = x.view(x.size(0), -1)
    xc = x - x.mean(dim=1).unsqueeze(1)
    xn = xc / (1e-8 + torch.sqrt(torch.sum(xc ** 2, dim=1))).unsqueeze(1)
    return xn.matmul(xn.transpose(1, 0)).clamp(-1, 1)


def test_similarity_matrix_matches_official_code():
    for x in (torch.randn(6, 8, 4, 4), torch.randn(6, 3, 4, 4), torch.randn(6, 8, 1, 1), torch.randn(6, 12)):
        assert torch.allclose(similarity_matrix(x), _similarity_matrix_official(x), atol=1e-6)
    r = similarity_matrix(torch.randn(6, 8, 4, 4))
    assert torch.allclose(r, r.t(), atol=1e-6) and torch.allclose(r.diag(), torch.ones(6), atol=1e-4)


def test_label_similarity_targets_and_gradient():
    y = torch.tensor([0, 0, 1, 2])
    r_y = similarity_matrix(F.one_hot(y, 4).float())
    assert torch.allclose(r_y[0, 1], torch.tensor(1.0), atol=1e-5)             # same class
    assert torch.allclose(r_y[0, 2], torch.tensor(-1 / 3), atol=1e-5)          # different class: -1/(C-1)
    h = torch.randn(4, 8, 4, 4, requires_grad=True)
    loss = label_similarity_loss(h, y, 4)
    loss.backward()
    assert loss.isfinite() and h.grad.abs().sum() > 0


# --------------------------------------------------------------------------- LocalKDLoss
def _block_and_inputs(k=1):
    student = build_student("vgg", 10, 16, widths=[8, 16, 16, 32])
    x = torch.randn(4, 3, 32, 32)
    feats = student.forward_features(x)
    return student, student.blocks[k], feats[k], torch.randint(0, 10, (4,))


def test_defaults_are_plain_cross_entropy_and_flags():
    loss = LocalKDLoss(None, None, 10).resolve(4)
    assert not (loss.uses_teacher or loss.uses_features or loss.needs_projector or loss.needs_sim_head)
    _, block, h, y = _block_and_inputs()
    logits = block.aux_head(h)
    value, parts = loss(1, block, h, logits, y, torch.randn(4, 10), None)
    assert set(parts) == {"ce"} and torch.allclose(value, F.cross_entropy(logits, y))


def test_unknown_keys_and_bad_values_raise():
    for kd in ({"alpha": 0.9}, {"hint_map": {0: 0}}, {"logit": {"weigth": 1.0}}, {"logit": {"loss": "mse"}},
               {"logit": {"weight": 1.5}}, {"hint": {"weight": -1}}, {"logit": {"ofa_variant": "x"}},
               {"hint": {"normalize": True}}, {"hint": {"scale": "l2"}}):
        with pytest.raises(ValueError):
            LocalKDLoss(kd, None, 10)
    with pytest.raises(ValueError):
        LocalKDLoss(None, {"sim": 0.5}, 10)
    with pytest.raises(ValueError):
        LocalKDLoss({"hint": {"weight": 1.0}}, None, 10).resolve(4)                       # no feature_map
    with pytest.raises(ValueError):
        LocalKDLoss({"logit": {"weight": 0.5, "blocks": [7]}}, None, 10).resolve(4)       # out of range
    with pytest.raises(ValueError):
        LocalKDLoss({"logit": {"blocks": "some"}}, None, 10).resolve(4)
    with pytest.raises(ValueError):
        LocalKDLoss({"sp": {"weight": 1.0}, "feature_map": {0: 5}}, None, 10).resolve(4).validate_teacher(4)


def test_resolve_normalises_indices():
    loss = LocalKDLoss({"logit": {"weight": 0.5, "blocks": [-1, 0]}, "sp": {"weight": 1.0},
                        "feature_map": {"0": 0, -1: "3"}}, {"heads": "last", "probes": False}, 10).resolve(4)
    assert loss.logit_blocks == [0, 3] and loss.feature_map == {0: 0, 3: 3}
    assert LocalKDLoss({"logit": {"blocks": "last"}}, None, 10).resolve(4).logit_blocks == [3]
    assert LocalKDLoss(None, None, 10).resolve(4).logit_blocks == [0, 1, 2, 3]
    assert loss.uses_teacher and loss.uses_features and not loss.needs_projector
    assert loss.has_feature_terms(0) and not loss.has_feature_terms(1)
    loss.validate_teacher(4)


def test_logit_kd_mix_and_block_selection():
    _, block, h, y = _block_and_inputs()
    logits, t_logits = block.aux_head(h), torch.randn(4, 10)
    loss = LocalKDLoss({"logit": {"weight": 0.9, "temperature": 4.0, "blocks": [1]}}, None, 10).resolve(4)
    value, parts = loss(1, block, h, logits, y, t_logits, None)
    expected = 0.1 * F.cross_entropy(logits, y) + 0.9 * soft_kd(logits, t_logits, 4.0)
    assert torch.allclose(value, expected, atol=1e-6) and set(parts) == {"ce", "kd"}
    assert all(not v.requires_grad for v in parts.values())
    assert torch.allclose(value, sum(parts.values()), atol=1e-6)
    _, parts0 = loss(0, block, h, logits, y, t_logits, None)            # block 0 is not in kd.logit.blocks
    assert set(parts0) == {"ce"}
    _, parts_no_teacher = loss(1, block, h, logits, y, None, None)
    assert set(parts_no_teacher) == {"ce"}
    replace = LocalKDLoss({"logit": {"weight": 1.0}}, None, 10).resolve(4)
    _, parts1 = replace(1, block, h, logits, y, t_logits, None)
    assert parts1["ce"] == 0 and parts1["kd"] > 0                       # KD replaces the label loss
    ofa = LocalKDLoss({"logit": {"weight": 0.5, "loss": "ofa", "temperature": 1.0, "ofa_gamma": 1.3}},
                      None, 10).resolve(4)
    value, _ = ofa(1, block, h, logits, y, t_logits, None)
    assert torch.allclose(value, 0.5 * F.cross_entropy(logits, y) + 0.5 * ofa_loss(logits, t_logits, y, 1.3, 1.0),
                          atol=1e-6)


def test_feature_terms_projector_and_logit_terms_flag():
    _, block, h, y = _block_and_inputs()
    t_feats = [torch.randn(4, 12, 8, 8), torch.randn(4, 24, 8, 8)]
    cfg = {"hint": {"weight": 2.0}, "attention": {"weight": 3.0}, "sp": {"weight": 5.0}, "feature_map": {1: 1}}
    loss = LocalKDLoss(cfg, None, 10).resolve(4)
    assert loss.needs_projector
    with pytest.raises(RuntimeError):
        loss(1, block, h, block.aux_head(h), y, None, t_feats)          # projector not attached
    block.attach_hint_projector(24)
    value, parts = loss(1, block, h, block.aux_head(h), y, None, t_feats)
    assert set(parts) == {"ce", "hint", "at", "sp"}
    expected = (F.cross_entropy(block.aux_head(h), y) + 2.0 * hint_loss(block.hint_proj(h), t_feats[1])
                + 3.0 * attention_transfer(h, t_feats[1]) + 5.0 * similarity_preserving(h, t_feats[1]))
    assert torch.allclose(value, expected, atol=1e-5)
    value, parts = loss(1, block, h, None, y, None, t_feats, logit_terms=False)
    assert set(parts) == {"hint", "at", "sp"}
    value0, parts0 = loss(0, block, h, None, y, None, t_feats, logit_terms=False)   # block 0 not mapped
    assert parts0 == {} and value0 == 0 and value0.requires_grad


def test_predsim_scaling_and_missing_sim_head():
    _, block, h, y = _block_and_inputs()
    loss = LocalKDLoss(None, {"sim_weight": 0.99}, 10).resolve(4)
    assert loss.needs_sim_head
    with pytest.raises(RuntimeError):
        loss(1, block, h, block.aux_head(h), y)
    block.attach_sim_head()
    logits = block.aux_head(h)
    value, parts = loss(1, block, h, logits, y)
    expected = 0.01 * F.cross_entropy(logits, y) + 0.99 * label_similarity_loss(block.sim_head(h), y, 10)
    assert torch.allclose(value, expected, atol=1e-6) and set(parts) == {"ce", "sim"}
    _, parts = loss(1, block, h, None, y, logit_terms=False)
    assert parts == {}                                                  # sim belongs to the logit terms
