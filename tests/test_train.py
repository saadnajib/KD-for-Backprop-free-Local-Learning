"""Training-loop tests: gradient isolation on the real path, mode validation, smoke runs, run directories."""
import glob
import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

import kdlocal.train as T
from kdlocal.losses import LocalKDLoss
from kdlocal.models import build_student
from kdlocal.utils import load_config

ROOT = os.path.join(os.path.dirname(__file__), "..")
CONFIGS = os.path.join(ROOT, "configs")
SMOKE = os.path.join(CONFIGS, "smoke.yaml")
SMALL = {"widths": [8, 16, 16, 32]}
SUMMARY_KEYS = {"name", "mode", "seed", "dataset", "student", "schedule", "epochs", "acc", "acc_blocks",
                "best_acc", "teacher_acc", "teacher", "params_inference_m", "params_training_m", "step_ms",
                "teacher_ms", "peak_mem_mb", "train_time_s", "git_commit", "config"}


def _grads(module):
    return [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in module.parameters()]


def _setup(kd=None, local=None, teacher_channels=(6, 12, 12, 24)):
    torch.manual_seed(0)
    student = build_student("vgg", 10, 16, **SMALL).eval()          # eval: BatchNorm is deterministic across passes
    loss = LocalKDLoss(kd, local, 10).resolve(4)
    if loss.needs_projector:
        for k, j in loss.feature_map.items():
            student.blocks[k].attach_hint_projector(teacher_channels[j])
    if loss.needs_sim_head:
        for b in student.blocks:
            b.attach_sim_head()
    x, y = torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,))
    t_logits = torch.randn(4, 10)
    t_feats = [torch.randn(4, c, s, s) for c, s in zip(teacher_channels, (16, 8, 4, 2))]
    return student, loss, x, y, t_logits, t_feats


KD_FULL = {"logit": {"weight": 0.7}, "hint": {"weight": 2.0}, "attention": {"weight": 3.0}, "sp": {"weight": 5.0},
           "feature_map": {0: 0, 1: 1, 2: 2, 3: 3}}


# --------------------------------------------------------------------------- step functions
@pytest.mark.parametrize("kd", [None, KD_FULL])
def test_local_step_gradients_equal_each_blocks_own_loss(kd):
    student, loss, x, y, t_logits, t_feats = _setup(kd)
    T.local_step(student, loss, x, y, t_logits, t_feats)
    full = [_grads(b) for b in student.blocks]
    for k, block in enumerate(student.blocks):
        student.zero_grad(set_to_none=True)
        h = x
        with torch.no_grad():
            for b in student.blocks[:k]:
                h = b(h)
        out = block(h)
        loss(k, block, out, block.aux_head(out), y, t_logits, t_feats)[0].backward()
        for g_full, g_alone in zip(full[k], _grads(block)):
            assert torch.allclose(g_full, g_alone, atol=1e-6)
        for earlier in student.blocks[:k]:                                # nothing leaks backwards
            assert all(p.grad is None for p in earlier.parameters())


def test_local_step_sequential_only_touches_the_active_block():
    student, loss, x, y, _, _ = _setup()
    T.local_step(student, loss, x, y, active=2)
    touched = [any(p.grad is not None for p in b.parameters()) for b in student.blocks]
    assert touched == [False, False, True, False]


def test_local_step_non_head_blocks_use_feature_terms_and_probes():
    kd = {"hint": {"weight": 1.0}, "feature_map": {0: 0, 1: 1, 2: 2, 3: 3}}
    student, loss, x, y, _, t_feats = _setup(kd, {"heads": "last"})
    parts = T.local_step(student, loss, x, y, None, t_feats, heads=[3], probes=True)
    assert {"b0_hint", "b0_probe", "b3_ce", "b3_hint"} <= set(parts) and "b0_ce" not in parts
    body_with = _grads(student.blocks[0].body)
    student.zero_grad(set_to_none=True)
    parts = T.local_step(student, loss, x, y, None, t_feats, heads=[3], probes=False)
    assert "b0_probe" not in parts
    for a, b in zip(body_with, _grads(student.blocks[0].body)):           # the probe cannot change the body
        assert torch.allclose(a, b, atol=1e-7)
    assert all(p.grad is None for p in student.blocks[0].aux_head.parameters())


def test_e2e_step_backprops_through_all_blocks_and_probes_are_inert():
    student, loss, x, y, _, _ = _setup()
    parts = T.e2e_step(student, loss, x, y, probes=True)
    assert set(parts) == {"b0_probe", "b1_probe", "b2_probe", "b3_ce"}
    with_probes = [_grads(b.body) for b in student.blocks]
    assert any(g.abs().sum() > 0 for g in with_probes[0])                 # the last head's loss reaches block 0
    assert any(p.grad.abs().sum() > 0 for p in student.blocks[0].aux_head.parameters())
    student.zero_grad(set_to_none=True)
    T.e2e_step(student, loss, x, y, probes=False)
    for k, block in enumerate(student.blocks):
        for a, b in zip(with_probes[k], _grads(block.body)):
            assert torch.allclose(a, b, atol=1e-7)
    assert all(p.grad is None for p in student.blocks[0].aux_head.parameters())
    last_only = _grads(student.blocks[0].body)
    student.zero_grad(set_to_none=True)
    T.e2e_step(student, loss, x, y, heads=[0, 1, 2, 3])                   # deep supervision changes the gradients
    assert any(not torch.allclose(a, b) for a, b in zip(last_only, _grads(student.blocks[0].body)))


def test_e2e_and_local_steps_agree_on_the_last_block():
    """Same loss object in both modes: the last block's own head gradient is identical."""
    student, loss, x, y, t_logits, t_feats = _setup(KD_FULL)
    T.local_step(student, loss, x, y, t_logits, t_feats)
    local = _grads(student.blocks[3].aux_head)
    student.zero_grad(set_to_none=True)
    T.e2e_step(student, loss, x, y, t_logits, t_feats, heads=[0, 1, 2, 3])
    for a, b in zip(local, _grads(student.blocks[3].aux_head)):
        assert torch.allclose(a, b, atol=1e-6)


def test_projectors_and_sim_heads_receive_gradients():
    student, loss, x, y, t_logits, t_feats = _setup(KD_FULL, {"sim_weight": 0.5})
    T.local_step(student, loss, x, y, t_logits, t_feats)
    for b in student.blocks:
        assert any(p.grad.abs().sum() > 0 for p in b.hint_proj.parameters())
        assert b.sim_head.weight.grad.abs().sum() > 0


# --------------------------------------------------------------------------- configuration
def _cfg(tmp_path, *overrides):
    return load_config(SMOKE, [f"out_dir={tmp_path}", *overrides])


NO_KD = ["kd.logit.weight=0", "kd.hint.weight=0", "kd.attention.weight=0", "kd.sp.weight=0"]


@pytest.mark.parametrize("overrides", [
    ["mode=local"],                                            # kd weights set, but not a kd mode
    ["mode=e2e"],
    ["mode=local_kd", *NO_KD],                                 # kd mode without any kd weight
    ["mode=e2e_kd", *NO_KD],
    ["mode=local_kd", "teacher={amp: false}"],                 # kd mode without checkpoint / allow_random
    ["mode=e2e_kd", "local.sim_weight=0.5"],
    ["mode=e2e_kd", "schedule=sequential"],
    ["mode=nonsense"],
    ["schedule=sometimes"],
    ["local.heads=[0, 1]"],                                    # the last block must carry the label loss
    ["local.heads=last", "kd.feature_map={3: 3}"],             # blocks 0-2 would get no training signal
    ["mode=local", *NO_KD, "local.heads=last"],                # same, without a teacher
    ["e2e.head=all", "mode=e2e_kd"],                           # typo in a section key
    ["kd.alpha=0.9"],                                          # old key name
    ["optim.name=lion"],
])
def test_validate_config_rejects_misconfiguration(tmp_path, overrides):
    with pytest.raises(ValueError):
        T.validate_config(_cfg(tmp_path, *overrides), 4)


def test_every_shipped_config_is_valid():
    files = sorted(glob.glob(os.path.join(CONFIGS, "*.yaml")))
    names = {os.path.basename(f) for f in files}
    assert {"e2e_baseline.yaml", "e2e_kd_logits.yaml", "local_baseline.yaml", "local_kd_logits.yaml"} <= names
    for f in files:
        if os.path.basename(f) == "base.yaml":
            continue
        cfg = load_config(f)
        plan = T.validate_config(cfg, 4)
        assert cfg["name"] == os.path.splitext(os.path.basename(f))[0]
        assert plan.kd == cfg["mode"].endswith("_kd") and 3 in plan.heads
        assert "name" not in (cfg.get("teacher") or {}) or cfg["teacher"].get("allow_random")
    lakd = T.validate_config(load_config(os.path.join(CONFIGS, "local_kd_lakd_sdm.yaml")), 4)
    assert lakd.heads == [3] and lakd.loss_fn.logit_weight == 0 and lakd.loss_fn.hint_weight > 0


def test_load_config_inheritance_overrides_and_name(tmp_path):
    cfg = load_config(os.path.join(CONFIGS, "e2e_baseline.yaml"),
                      ["teacher.checkpoint=x.pt", "optim.lr=0.1", "new.section.key=[1, 2]", "seed=3"])
    assert cfg["name"] == "e2e_baseline" and cfg["mode"] == "e2e" and cfg["data"]["batch_size"] == 128
    assert cfg["teacher"] == {"amp": True, "checkpoint": "x.pt"} and cfg["optim"]["lr"] == 0.1
    assert cfg["new"]["section"]["key"] == [1, 2] and cfg["seed"] == 3
    T.validate_config(cfg, 4)                                  # a teacher section on a non-kd mode is ignored
    with pytest.raises(ValueError):
        load_config(SMOKE, ["not-an-override"])


# --------------------------------------------------------------------------- full runs on FakeData
RUNS = {
    "e2e": ["mode=e2e", *NO_KD],
    "e2e_kd_logits": ["mode=e2e_kd", "kd.hint.weight=0", "kd.attention.weight=0", "kd.sp.weight=0",
                      "kd.logit.blocks=last"],
    "e2e_kd_hints_all_heads": ["mode=e2e_kd", "e2e.heads=all"],
    "local": ["mode=local", *NO_KD],
    "local_predsim": ["mode=local", *NO_KD, "local.sim_weight=0.99", "optim.name=adam", "optim.lr=5.0e-4"],
    "local_kd_kl": ["kd.hint.weight=0", "kd.attention.weight=0", "kd.sp.weight=0"],
    "local_kd_ofa": ["kd.hint.weight=0", "kd.attention.weight=0", "kd.sp.weight=0", "kd.logit.loss=ofa",
                     "kd.logit.temperature=1.0", "kd.logit.ofa_gamma=1.3"],
    "local_kd_all_terms": [],
    "local_kd_lakd_style": ["kd.logit.weight=0", "kd.attention.weight=0", "kd.sp.weight=0", "local.heads=last",
                            "kd.hint.scale=var"],
    "local_kd_sequential_resnet": ["schedule=sequential", "student.arch=resnet",
                                   "student.kwargs={widths: [8, 16, 16, 32]}", "data.batch_size=64"],
}


@pytest.mark.parametrize("name", sorted(RUNS))
def test_smoke_training(tmp_path, name):
    cfg = _cfg(tmp_path, f"name={name}", "epochs=2", *RUNS[name])
    summary = T.train(cfg)
    assert set(summary) == SUMMARY_KEYS
    run_dir = os.path.join(tmp_path, f"fake_{cfg['student']['arch']}", name, "seed0")
    for f in ("config.yaml", "metrics.jsonl", "summary.json", "student.pt"):
        assert os.path.exists(os.path.join(run_dir, f)), f
    rows = [json.loads(line) for line in open(os.path.join(run_dir, "metrics.jsonl"))]
    assert len(rows) == summary["epochs"] == (4 if "sequential" in name else 2)
    assert json.load(open(os.path.join(run_dir, "summary.json")))["acc"] == summary["acc"]
    assert len(summary["acc_blocks"]) == 4 and summary["acc"] == summary["acc_blocks"][-1] == rows[-1]["acc"]
    for row in rows:
        assert all(v == v and abs(v) != float("inf") for v in row.values() if isinstance(v, float)), row
        assert row["peak_mem_mb"] is None and row["step_ms"] > 0
    is_kd = cfg["mode"].endswith("_kd")
    assert (summary["teacher"] is not None) == is_kd == isinstance(summary["teacher_acc"], float)
    assert (rows[0]["teacher_ms"] > 0) == is_kd
    assert summary["params_training_m"] >= summary["params_inference_m"] > 0
    keys = set(rows[-1])
    if name == "e2e":
        assert {"b0_probe", "b3_ce"} <= keys and "b0_ce" not in keys
    if name == "e2e_kd_hints_all_heads":
        assert {"b0_ce", "b0_kd", "b0_hint", "b3_kd"} <= keys
    if name == "local_predsim":
        assert {"b0_sim", "b3_sim"} <= keys
    if name == "local_kd_lakd_style":
        assert {"b0_hint", "b0_probe", "b3_ce", "b3_hint"} <= keys and "b0_ce" not in keys and "b3_kd" not in keys
    if "sequential" in name:
        assert [r["active_block"] for r in rows] == [0, 1, 2, 3]
        assert "b0_ce" in rows[0] and "b1_ce" not in rows[0] and "b3_ce" in rows[3]
        assert summary["teacher"]["name"] == "resnet18"


def test_optimizer_contains_projectors_and_sim_heads(tmp_path, monkeypatch):
    seen = {}
    real = T.make_optimizer

    def spy(params, cfg, steps):
        params = list(params)
        seen["n"] = sum(p.numel() for p in params)
        return real(params, cfg, steps)
    monkeypatch.setattr(T, "make_optimizer", spy)
    summary = T.train(_cfg(tmp_path, "local.sim_weight=0.5"))
    assert abs(seen["n"] - summary["params_training_m"] * 1e6) < 0.5
    state = torch.load(os.path.join(tmp_path, "fake_vgg", "smoke", "seed0", "student.pt"))["model"]
    assert any("hint_proj" in k for k in state) and any("sim_head" in k for k in state)


def test_run_directories_are_never_mixed(tmp_path):
    cfg = _cfg(tmp_path, "mode=local", *NO_KD, "epochs=2")
    T.train(cfg)
    with pytest.raises(FileExistsError):
        T.train(cfg)
    T.train(_cfg(tmp_path, "mode=local", *NO_KD, "epochs=1", "overwrite=true"))
    metrics = os.path.join(tmp_path, "fake_vgg", "smoke", "seed0", "metrics.jsonl")
    assert len(open(metrics).readlines()) == 1                             # truncated, not appended
    T.train(_cfg(tmp_path, "mode=local", *NO_KD, "seed=1"))                 # another seed gets its own directory
    assert os.path.exists(os.path.join(tmp_path, "fake_vgg", "smoke", "seed1", "summary.json"))


def test_kd_run_without_a_trained_teacher_fails_loudly(tmp_path):
    with pytest.raises(ValueError, match="train_teacher"):
        T.train(_cfg(tmp_path, "teacher={amp: false}"))
    with pytest.raises((ValueError, FileNotFoundError)):
        T.train(_cfg(tmp_path, "teacher={checkpoint: does/not/exist.pt}"))


def test_collector_and_cli_work_on_real_runs(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    for mode_overrides in (["mode=local", *NO_KD, "name=cli_local"], ["name=cli_local_kd"]):
        out = subprocess.run([sys.executable, "-m", "kdlocal.train", "--config", SMOKE, f"out_dir={tmp_path}",
                              *mode_overrides], env=env, capture_output=True, text=True, cwd=ROOT)
        assert out.returncode == 0, out.stderr[-2000:]
        assert "done: acc=" in out.stdout
    spec = importlib.util.spec_from_file_location("collect_results", os.path.join(ROOT, "scripts", "collect_results.py"))
    collect = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collect)
    report = os.path.join(tmp_path, "results.md")
    assert collect.main(["--runs", str(tmp_path), "--out", report]) == 0
    text = open(report).read()
    assert "cli_local" in text and "cli_local_kd" in text and "resnet18" in text
