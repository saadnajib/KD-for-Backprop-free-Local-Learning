"""Training memory of the student, per block, with the teacher reported separately.

`peak_mem_mb` in the run logs is the peak of the WHOLE training step on one GPU (student, optimizer state,
teacher). That is not the number local learning is about: its blocks need no memory of each other, so the
relevant figure is the block that needs the most ("max block"), against the full network for backprop.

Columns (MB, one batch):
  student   memory a training step adds on top of weights and optimizer state: activations kept for the backward
            pass, gradients, temporaries, and the step's input. e2e: the whole network. local: the largest block.
  per block the same for every block (local modes only)
  teacher   peak that the teacher's forward pass adds, on top of its weights
  t_feats   teacher feature maps kept until the student step is done (0 for logit-only KD)
  t_weights teacher parameters and buffers
Monitoring probes (heads of e2e / non-head blocks on detached features) are switched off: they are not training.

On CUDA all figures are allocator peaks. On CPU there is no peak counter, so `student` is the size of the tensors
autograd saves for the backward pass (activations only) and `teacher` is not available.

    python scripts/profile_memory.py                                    # ResNet-18, all grid configs
    python scripts/profile_memory.py --configs local_kd_features --set student.arch=vgg
Weights do not affect memory, so the teacher is an untrained ResNet-50 and the images are random.
"""
import argparse
import os
import sys
import warnings

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from kdlocal.models.student import build_student  # noqa: E402
from kdlocal.train import e2e_step, local_step, make_optimizer, setup_teacher, validate_config  # noqa: E402
from kdlocal.utils import load_config  # noqa: E402

MB = 2 ** 20
GRID = ["e2e_baseline", "local_baseline", "e2e_kd_logits", "local_kd_logits", "e2e_kd_features", "local_kd_features",
        "e2e_kd_hints", "local_kd_hints", "e2e_kd_ofa", "local_kd_ofa", "e2e_kd_attention", "local_kd_attention",
        "local_kd_lakd_sdm"]


def nbytes(t):
    return t.numel() * t.element_size()


class SegmentMeter:
    """Memory added within consecutive segments of one step; `start()` closes the previous segment."""

    def __init__(self, device, params=()):
        self.device, self.cuda = device, device.type == "cuda"
        self.skip = {p.untyped_storage().data_ptr() for p in params}
        self.segments, self.open = [], False

    def start(self, inp):
        self.stop()
        self.open, self.extra, self.saved = True, nbytes(inp), {}
        self.inp_ptr = inp.untyped_storage().data_ptr()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
            self.base = torch.cuda.memory_allocated(self.device)

    def stop(self):
        if self.open:
            added = (torch.cuda.max_memory_allocated(self.device) - self.base if self.cuda
                     else sum(self.saved.values()))
            self.segments.append((added + self.extra) / MB)
            self.open = False

    def pack(self, t):
        """saved_tensors hook (CPU): count each storage once; weights, teacher maps and the step's input are
        not activations of the student."""
        ptr = t.untyped_storage().data_ptr()
        if self.open and ptr not in self.skip and ptr != self.inp_ptr:
            self.saved[ptr] = t.untyped_storage().nbytes()
        return t


def profile(cfg, device, batch_size=128, num_classes=10):
    """One measured training step of `cfg`; returns a dict of MB figures."""
    s = cfg["student"]
    student = build_student(s["arch"], num_classes, s.get("aux_hidden", 256), **(s.get("kwargs") or {}))
    plan = validate_config(cfg, len(student.blocks), num_classes)
    if plan.sequential:
        raise ValueError("profile_memory measures schedule=simultaneous only")
    teacher = None
    if plan.kd:
        cfg["teacher"] = {"amp": cfg["teacher"].get("amp", True), "allow_random": True,
                          "name": "resnet50", "source": "torchvision"}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            teacher = setup_teacher(cfg, plan.loss_fn, student, num_classes, "cifar10", 32, device)
    if plan.loss_fn.needs_sim_head:
        for k in plan.heads:
            student.blocks[k].attach_sim_head()
    student.to(device).train()
    opt, _ = make_optimizer(student.parameters(), cfg["optim"], 2)
    x = torch.randn(batch_size, 3, 32, 32, device=device)
    y = torch.randint(num_classes, (batch_size,), device=device)
    step = e2e_step if plan.e2e else local_step
    out = {"teacher": None, "t_feats": 0.0, "t_weights": 0.0}

    def forward_teacher():
        return teacher(x) if teacher is not None else (None, None)

    if device.type == "cuda":              # warm-up: optimizer state must exist before the measured step
        step(student, plan.loss_fn, x, y, *forward_teacher(), heads=plan.heads, probes=False)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    t_logits, t_feats = forward_teacher()
    if teacher is not None:
        if device.type == "cuda":
            out["teacher"] = (torch.cuda.max_memory_allocated(device) - base) / MB
        out["t_feats"] = sum(nbytes(f) for f in t_feats) / MB
        out["t_weights"] = sum(nbytes(t) for t in teacher.state_dict().values()) / MB

    meter = SegmentMeter(device, [*student.parameters(), *(t_feats or [])])      # t_feats have their own column
    handles = []
    if plan.e2e:
        meter.start(x)
    else:
        handles = [b.register_forward_pre_hook(lambda _m, inp: meter.start(inp[0])) for b in student.blocks]

    def run():
        step(student, plan.loss_fn, x, y, t_logits, t_feats, heads=plan.heads, probes=False)

    if device.type == "cuda":
        run()
    else:
        with torch.autograd.graph.saved_tensors_hooks(meter.pack, lambda t: t):
            run()
    meter.stop()
    for h in handles:
        h.remove()
    out["student"] = max(meter.segments)
    out["blocks"] = [] if plan.e2e else meter.segments
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=GRID, help="config names in configs/ (without .yaml)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--set", nargs="*", default=["student.arch=resnet"], help="config overrides, key=value")
    a = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    what = f"CUDA peaks, {torch.cuda.get_device_name()}" if device.type == "cuda" else "CPU: saved activations only"
    print(f"batch {a.batch_size}, {' '.join(a.set)}, {what}, torch {torch.__version__}\n")
    print("| run | student (MB) | per block (MB) | teacher (MB) | t_feats (MB) | t_weights (MB) |")
    print("|---|---|---|---|---|---|")
    for name in a.configs:
        r = profile(load_config(os.path.join(ROOT, "configs", f"{name}.yaml"), a.set), device, a.batch_size)
        t = "n/a" if r["teacher"] is None else f"{r['teacher']:.0f}"
        print(f"| {name} | {r['student']:.0f} | {' / '.join(f'{b:.0f}' for b in r['blocks']) or '—'} | {t} | "
              f"{r['t_feats']:.0f} | {r['t_weights']:.0f} |", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
