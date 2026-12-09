"""Tests for scripts/collect_results.py and the shell launchers (no torch, no network)."""
import csv
import importlib.util
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DASH = "—"

_spec = importlib.util.spec_from_file_location("collect_results", ROOT / "scripts" / "collect_results.py")
cr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cr)

TEACHER_META = {"name": "resnet50", "source": "torchvision", "num_classes": 10, "image_size": 224,
                "teacher_stats": [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]], "data": "cifar10",
                "feature_layers": ["layer1", "layer2", "layer3", "layer4"]}


def _summary(name, mode, seed, acc, dataset="cifar10", **kw):
    s = {"name": name, "mode": mode, "seed": seed, "dataset": dataset, "student": "vgg",
         "schedule": "simultaneous", "epochs": 2, "acc": acc, "acc_blocks": [acc - 20, acc - 10, acc],
         "best_acc": acc, "teacher_acc": None, "teacher": None, "params_inference_m": 1.234,
         "params_training_m": 2.0, "step_ms": 10.0, "teacher_ms": 0.0, "peak_mem_mb": None,
         "train_time_s": 1.0, "git_commit": None, "config": {}}
    s.update(kw)
    return s


def _write(root, s):
    d = root / f"{s['dataset']}_{s['student']}" / s["name"] / f"seed{s['seed']}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps(s))
    (d / "metrics.jsonl").write_text(json.dumps({"epoch": 1, "acc": s["acc"]}) + "\n")


@pytest.fixture
def runs(tmp_path):
    root = tmp_path / "runs"
    _write(root, _summary("e2e_vgg", "e2e", 0, 90.0, step_ms=10.0, peak_mem_mb=100.0))
    _write(root, _summary("e2e_vgg", "e2e", 1, 92.0, step_ms=20.0, peak_mem_mb=None))
    _write(root, _summary("local_vgg", "local", 0, 80.0))
    _write(root, _summary("local_vgg", "local", 1, 84.0))
    _write(root, _summary("localkd_vgg", "local_kd", 0, 85.5, teacher=TEACHER_META, teacher_acc=95.123,
                          teacher_ms=3.0))
    # a second dataset without an e2e reference; teacher meta present but teacher_acc missing
    s = _summary("local_vgg", "local", 0, 50.0, dataset="cifar100", teacher={"name": "resnet50"})
    del s["teacher_acc"], s["peak_mem_mb"], s["step_ms"]
    _write(root, s)
    # incomplete run: metrics only, with a truncated last line
    inc = root / "cifar10_vgg" / "local_kd_crashed" / "seed0"
    inc.mkdir(parents=True)
    (inc / "metrics.jsonl").write_text(json.dumps({"epoch": 0, "acc": 40.0}) + "\n"
                                       + json.dumps({"epoch": 1, "acc": 55.25}) + "\n" + '{"epoch": 2, "ac')
    return root


def _groups(runs, reference=None):
    summaries, incomplete = cr.load_runs(str(runs))
    return {(g["dataset"], g["name"]): g for g in cr.build_groups(summaries, reference)}, incomplete


def _row(text, name, section):
    """Cells of the table row for `name` inside the `## section` block."""
    block = text.split(f"## {section}\n", 1)[1].split("\n## ", 1)[0]
    for line in block.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] == name:
            return cells
    raise AssertionError(f"{name} not in {section}")


def test_mean_std(runs):
    g, _ = _groups(runs)
    e2e, local, kd = g["cifar10", "e2e_vgg"], g["cifar10", "local_vgg"], g["cifar10", "localkd_vgg"]
    assert e2e["n_seeds"] == 2 and e2e["acc_mean"] == pytest.approx(91.0)
    assert e2e["acc_std"] == pytest.approx(math.sqrt(2.0))           # sample std of (90, 92)
    assert local["acc_std"] == pytest.approx(math.sqrt(8.0))         # sample std of (80, 84)
    assert e2e["acc_blocks"] == pytest.approx([71.0, 81.0, 91.0])
    assert e2e["step_ms"] == pytest.approx(15.0) and e2e["peak_mem_mb"] == pytest.approx(100.0)
    assert kd["n_seeds"] == 1 and kd["acc_std"] is None
    assert kd["teacher"] == "resnet50" and kd["teacher_acc"] == pytest.approx(95.123)


def test_delta_and_reference(runs):
    g, _ = _groups(runs)
    assert g["cifar10", "e2e_vgg"]["delta"] == pytest.approx(0.0)
    assert g["cifar10", "local_vgg"]["delta"] == pytest.approx(82.0 - 91.0)
    assert g["cifar10", "localkd_vgg"]["delta"] == pytest.approx(85.5 - 91.0)
    assert g["cifar100", "local_vgg"]["delta"] is None                # no e2e run for cifar100
    g, _ = _groups(runs, reference="local_vgg")
    assert g["cifar10", "localkd_vgg"]["delta"] == pytest.approx(85.5 - 82.0)
    assert g["cifar100", "local_vgg"]["delta"] == pytest.approx(0.0)
    g, _ = _groups(runs, reference="nonexistent")
    assert all(x["delta"] is None for x in g.values())


def test_ambiguous_reference(runs):
    _write(runs, _summary("e2e_other", "e2e", 0, 70.0))
    g, _ = _groups(runs)
    assert all(x["delta"] is None for k, x in g.items() if k[0] == "cifar10")


def test_markdown(runs, tmp_path):
    out = tmp_path / "docs" / "results.md"
    assert cr.main(["--runs", str(runs), "--out", str(out)]) == 0
    text = out.read_text()
    first = text.splitlines()[0]
    assert "generated" in first.lower() and "do not edit" in first.lower()
    # ordering: dataset, then mode order e2e < local < local_kd
    assert text.index("## cifar10 / vgg K=3") < text.index("## cifar100 / vgg K=3") < text.index("## Incomplete runs")
    sec = text.split("## cifar10 / vgg", 1)[1].split("## cifar100", 1)[0]
    assert sec.index("| e2e_vgg |") < sec.index("| local_vgg |") < sec.index("| localkd_vgg |")

    e2e = _row(text, "e2e_vgg", "cifar10 / vgg K=3")
    assert e2e[1:6] == ["e2e", DASH, "2", "91.00 ± 1.41", "+0.00"]
    assert e2e[6] == "71.00 / 81.00 / 91.00" and e2e[9] == "100" and e2e[10] == "1.23" and e2e[11] == "2"
    kd = _row(text, "localkd_vgg", "cifar10 / vgg K=3")
    assert kd[2] == "resnet50 (95.12)" and kd[4] == f"85.50 ± {DASH}" and kd[5] == "-5.50"
    assert kd[9] == DASH                                               # null peak_mem_mb
    c100 = _row(text, "local_vgg", "cifar100 / vgg K=3")
    assert c100[2] == "resnet50" and c100[5] == DASH and c100[7] == DASH and c100[9] == DASH

    inc = _row(text, os.path.join("cifar10_vgg", "local_kd_crashed", "seed0"), "Incomplete runs")
    assert inc[1:] == ["1", "55.25"]
    assert "localkd_vgg" not in text.split("## Incomplete runs", 1)[1]


def test_csv(runs, tmp_path):
    path = tmp_path / "r.csv"
    assert cr.main(["--runs", str(runs), "--out", str(tmp_path / "r.md"), "--csv", str(path)]) == 0
    rows = list(csv.DictReader(path.open()))
    assert [(r["dataset"], r["name"]) for r in rows] == [
        ("cifar10", "e2e_vgg"), ("cifar10", "local_vgg"), ("cifar10", "localkd_vgg"), ("cifar100", "local_vgg")]
    e2e, kd = rows[0], rows[2]
    assert float(e2e["acc_mean"]) == pytest.approx(91.0) and float(e2e["acc_std"]) == pytest.approx(math.sqrt(2))
    assert float(e2e["acc_b0"]) == pytest.approx(71.0)
    assert kd["acc_std"] == "" and kd["peak_mem_mb"] == "" and float(kd["delta"]) == pytest.approx(-5.5)
    assert rows[3]["delta"] == "" and rows[3]["reference"] == ""


def test_no_runs(tmp_path, capsys):
    out = tmp_path / "results.md"
    assert cr.main(["--runs", str(tmp_path / "missing"), "--out", str(out)]) == 0
    assert "No runs found" in capsys.readouterr().out and not out.exists()


def test_missing_optional_keys(tmp_path):
    d = tmp_path / "runs" / "x" / "seed0"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"name": "bare", "dataset": "cifar10", "student": "vgg"}))
    bad = tmp_path / "runs" / "broken"
    bad.mkdir()
    (bad / "summary.json").write_text("{not json")
    assert cr.main(["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "o.md"),
                    "--csv", str(tmp_path / "o.csv")]) == 0
    cells = _row((tmp_path / "o.md").read_text(), "bare", "cifar10 / vgg")      # no acc_blocks: no K
    assert cells[1:] == [DASH, DASH, "1", DASH, DASH, DASH, DASH, DASH, DASH, DASH, DASH]


bash = shutil.which("bash")
SLURM = ROOT / "scripts" / "slurm"
SCRIPTS = [ROOT / "scripts" / "run_baselines.sh", SLURM / "baselines.sbatch", SLURM / "job.sbatch",
           SLURM / "run_in_env.sh", SLURM / "submit_all.sh"]


@pytest.mark.skipif(bash is None, reason="bash not available")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_shell_syntax(script):
    assert os.access(script, os.X_OK), f"{script} is not executable"
    subprocess.run([bash, "-n", str(script)], check=True)


def _sbatch(tmp_path, task_id, **env):
    e = {**os.environ, "SLURM_SUBMIT_DIR": str(tmp_path), "SLURM_ARRAY_TASK_ID": str(task_id), **env}
    return subprocess.run([bash, str(SCRIPTS[1])], env=e, capture_output=True, text=True, timeout=30)


@pytest.mark.skipif(bash is None, reason="bash not available")
def test_sbatch_index_mapping_and_fail_fast(tmp_path):
    # id 5 -> CONFIGS[5 % 4] = e2e_kd_logits, SEEDS[5 // 4] = 1 ; no checkpoint in tmp_path -> fails fast
    r = _sbatch(tmp_path, 5, SEEDS="0 1 2")
    assert "array task 5 -> config=e2e_kd_logits seed=1" in r.stdout
    assert r.returncode == 3 and "teacher checkpoint" in r.stderr and "train_teacher.py" in r.stderr
    r = _sbatch(tmp_path, 7, SEEDS="3 4")
    assert "config=local_kd_logits seed=4" in r.stdout and r.returncode == 3
    r = _sbatch(tmp_path, 4, SEEDS="0")
    assert r.returncode == 2 and "out of range" in r.stderr


@pytest.mark.skipif(bash is None, reason="bash not available")
def test_submit_all_dry_run_orders_teacher_before_students(tmp_path):
    env = {**os.environ, "DRY_RUN": "1", "SEEDS": "0 1", "DATASET": "cifar100"}
    r = subprocess.run([bash, str(SLURM / "submit_all.sh")], env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    cmds = [l for l in r.stderr.splitlines() if l.startswith("[dry-run]")]
    if not (ROOT / "checkpoints" / "teacher_resnet50_cifar100.pt").exists():
        assert len(cmds) == 2 and "train_teacher.py" in cmds[0] and "--dataset cifar100" in cmds[0]
        assert "--dependency=afterok:" in cmds[1]
    assert "--array=0-7" in cmds[-1] and "baselines.sbatch" in cmds[-1]


@pytest.mark.skipif(bash is None, reason="bash not available")
def test_run_in_env_without_container(tmp_path):
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text("export ACTIVATED=yes\n")
    env = {**os.environ, "KD_CONTAINER": "none", "KD_REPO": str(tmp_path), "KD_VENV": str(tmp_path / "venv")}
    r = subprocess.run([bash, str(SLURM / "run_in_env.sh"), "bash", "-c", 'echo "$ACTIVATED $PYTHONPATH $(pwd)" "a b"'],
                       env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert f"yes src {tmp_path}" in r.stdout
    r = subprocess.run([bash, str(SLURM / "run_in_env.sh"), "true"],
                       env={**env, "KD_VENV": str(tmp_path / "missing")}, capture_output=True, text=True)
    assert r.returncode == 2 and "no virtualenv" in r.stderr


def test_runs_with_different_depths_get_separate_references(tmp_path):
    for name, mode, acc, k in (("e2e4", "e2e", 93.0, 4), ("loc4", "local", 92.0, 4),
                               ("e2e8", "e2e", 94.0, 8), ("loc8", "local", 92.5, 8)):
        d = tmp_path / "runs" / name / "seed0"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"name": name, "dataset": "cifar10", "student": "vgg",
                                                    "mode": mode, "seed": 0, "acc": acc, "acc_blocks": [acc] * k}))
    assert cr.main(["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "o.md")]) == 0
    text = (tmp_path / "o.md").read_text()
    assert _row(text, "loc4", "cifar10 / vgg K=4")[5] == "-1.00"
    assert _row(text, "loc8", "cifar10 / vgg K=8")[5] == "-1.50"


def test_same_depth_different_split_and_different_depth_same_split_are_separated(tmp_path):
    rows = (("a", "e2e", 93.0, 4, None), ("b", "e2e", 94.0, 4, 8), ("c", "local", 92.0, 4, 8))
    for name, mode, acc, k, layers in rows:
        d = tmp_path / "runs" / name / "seed0"
        d.mkdir(parents=True)
        cfg = {"student": {"kwargs": {"widths": [8] * layers}}} if layers else {"student": {}}
        (d / "summary.json").write_text(json.dumps({"name": name, "dataset": "cifar10", "student": "vgg", "mode": mode,
                                                    "seed": 0, "acc": acc, "acc_blocks": [acc] * k, "config": cfg}))
    assert cr.main(["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "o.md")]) == 0
    text = (tmp_path / "o.md").read_text()
    assert "## cifar10 / vgg K=4" in text and "## cifar10 / vgg L=8 K=4" in text
    assert _row(text, "c", "cifar10 / vgg L=8 K=4")[5] == "-2.00"
