import os
import sys

import pytest
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from profile_memory import SegmentMeter, profile  # noqa: E402
from kdlocal.utils import load_config  # noqa: E402

CPU = torch.device("cpu")


def _run(name, bs=4):
    return profile(load_config(os.path.join(ROOT, "configs", f"{name}.yaml"), ["student.arch=resnet"]), CPU, bs)


def test_local_reports_the_largest_block_and_is_below_e2e():
    e2e, local = _run("e2e_baseline"), _run("local_baseline")
    assert e2e["blocks"] == [] and len(local["blocks"]) == 4
    assert local["student"] == max(local["blocks"]) < e2e["student"]
    # together the blocks hold more than the whole network: boundary tensors count in both neighbouring blocks
    # (output of one, input of the next) and local training has three more heads
    assert e2e["student"] < sum(local["blocks"]) < 1.5 * e2e["student"]


def test_saved_activations_scale_with_the_batch():
    assert _run("local_baseline", 8)["student"] == pytest.approx(2 * _run("local_baseline", 4)["student"], rel=0.01)


def test_meter_counts_a_shared_storage_once_and_ignores_weights():
    w, x = torch.randn(256, 256, requires_grad=True), torch.randn(256, 256)
    m = SegmentMeter(CPU, [w])
    m.start(x)
    with torch.autograd.graph.saved_tensors_hooks(m.pack, lambda t: t):
        h = (x @ w).exp()                  # saves x, w and exp's output
        (h * h).sum().backward()           # saves h twice (same storage)
    m.stop()
    assert m.segments == [pytest.approx(2 * 256 * 256 * 4 / 2 ** 20)]      # x (step input) + h
