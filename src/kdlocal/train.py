"""Train a student end-to-end, with local losses, or with local losses + KD.

    python -m kdlocal.train --config configs/local_baseline.yaml
    python -m kdlocal.train --config configs/local_kd_logits.yaml kd.alpha=0.9

Modes (cfg.mode):
  e2e       standard backprop through the whole student (upper-bound baseline);
            loss on the last aux head, optional logit KD on that head.
  local     gradient-isolated blocks, each trained with its own CE loss
            (Nøkland & Eidnes 2019 / DGL baseline).
  local_kd  as `local` but each block's loss is a LocalKDLoss mixing CE,
            soft-label KD, hint regression and SP-KD from a frozen teacher.

Schedules for local modes (cfg.schedule):
  simultaneous  all blocks updated on every batch (DGL / "decoupled greedy")
  sequential    block k trained for `epochs_per_block` epochs, then frozen
                (classic layer-wise greedy training)

In local modes each block calls .backward() immediately and its graph is freed
before the next block runs, so peak activation memory ~ one block, which is
what we report for RQ4.
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

from .data import get_loaders
from .losses import LocalKDLoss, soft_kd
from .models import build_student, build_teacher
from .utils import JsonlLogger, load_config, peak_memory_mb, set_seed, timer


def make_optimizer(params, cfg, steps):
    opt = torch.optim.SGD(params, lr=cfg["lr"], momentum=cfg.get("momentum", 0.9),
                          weight_decay=cfg.get("weight_decay", 5e-4), nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    return opt, sched


@torch.no_grad()
def evaluate(student, loader, device):
    student.eval()
    correct, total = None, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        outs = student.forward_all_heads(x)
        c = torch.stack([(o.argmax(1) == y).sum() for o in outs]).cpu()
        correct = c if correct is None else correct + c
        total += y.numel()
    student.train()
    return (correct.float() / total * 100).tolist()


def attach_projectors(student, teacher, kd_loss, image_size, device):
    """Create HintProjectors sized from a dummy teacher forward pass."""
    if kd_loss.beta <= 0 or not kd_loss.hint_map:
        return
    _, feats = teacher(torch.zeros(1, 3, image_size, image_size, device=device))
    for k, j in kd_loss.hint_map.items():
        f = feats[j]
        student.blocks[k].attach_hint_projector(f.shape[1], tuple(f.shape[-2:]))
    student.to(device)


def teacher_input(x, cfg):
    s = cfg.get("teacher", {}).get("image_size")
    return F.interpolate(x, size=s, mode="bilinear", align_corners=False) if s and s != x.shape[-1] else x


def local_step(student, kd_loss, x, y, t_logits=None, t_feats=None, active=None):
    """One gradient-isolated update pass over the blocks (no optimizer step).

    Each block's input is detached and its loss is backpropagated immediately,
    so only one block's graph is alive at a time. With `active` set
    (sequential schedule) blocks < active run frozen and blocks > active are skipped.
    """
    parts, h = {}, x
    for k, block in enumerate(student.blocks):
        if active is not None and k > active:
            break
        if active is not None and k < active:
            with torch.no_grad():
                h = block(h)
            continue
        h = block(h.detach())
        loss, p = kd_loss(k, block, h, block.aux_head(h), y, t_logits, t_feats)
        loss.backward()
        for name, v in p.items():
            parts[f"b{k}_{name}"] = v
    return parts


def set_block_modes(student, active):
    """Sequential schedule: frozen blocks in eval mode so BN stats stay fixed."""
    student.train()
    if active is not None:
        for b in student.blocks[:active]:
            b.eval()


def train(cfg):
    set_seed(cfg.get("seed", 0))
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    d = cfg["data"]
    train_loader, test_loader, n_cls = get_loaders(d["name"], d.get("root", "./data"),
                                                   d.get("batch_size", 128), d.get("num_workers", 4))
    s = cfg["student"]
    student = build_student(s["arch"], n_cls, s.get("aux_hidden", 256), **s.get("kwargs", {})).to(device)
    n_blocks = len(student.blocks)

    mode = cfg["mode"]
    teacher, kd_loss = None, LocalKDLoss(cfg.get("kd", {})).resolve(n_blocks)
    if mode == "local_kd" or (mode == "e2e" and cfg.get("kd", {}).get("alpha", 0) > 0):
        t = cfg["teacher"]
        teacher = build_teacher(t["name"], n_cls, t.get("checkpoint"), t.get("feature_layers")).to(device)
        attach_projectors(student, teacher, kd_loss, t.get("image_size") or 32, device)

    sequential = mode != "e2e" and cfg.get("schedule", "simultaneous") == "sequential"
    epb = cfg.get("epochs_per_block", 1)
    epochs = epb * n_blocks if sequential else cfg["epochs"]
    steps = len(train_loader)
    if not sequential:
        opt, sched = make_optimizer(student.parameters(), cfg["optim"], epochs * steps)

    run_dir = os.path.join(cfg.get("out_dir", "runs"), cfg.get("name", f"{mode}_{int(time.time())}"))
    logger = JsonlLogger(run_dir, cfg)
    print(f"device={device} mode={mode} sequential={sequential} blocks={n_blocks} "
          f"params={sum(p.numel() for p in student.parameters())/1e6:.2f}M")

    for epoch in range(epochs):
        active = epoch // epb if sequential else None
        if sequential and epoch % epb == 0:
            # fresh optimizer + full cosine cycle per block (otherwise later blocks train at LR~0)
            opt, sched = make_optimizer(student.blocks[active].parameters(), cfg["optim"], epb * steps)
        set_block_modes(student, active)
        step_times, sums, n = [], {}, 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with timer(step_times, device):
                t_logits = t_feats = None
                if teacher is not None:
                    t_logits, t_feats = teacher(teacher_input(x, cfg))
                opt.zero_grad(set_to_none=True)
                if mode == "e2e":
                    logits = student(x)
                    loss = F.cross_entropy(logits, y)
                    if t_logits is not None:
                        a = kd_loss.alpha
                        loss = (1 - a) * loss + a * soft_kd(logits, t_logits, kd_loss.T)
                    loss.backward()
                    parts = {"loss": loss.detach()}
                else:
                    parts = local_step(student, kd_loss, x, y, t_logits, t_feats, active)
                opt.step()
                sched.step()
            for k_, v in parts.items():
                sums[k_] = sums.get(k_, 0.0) + v
            n += 1
        peak = peak_memory_mb(device)   # train-step peak (includes teacher forward), before eval
        accs = evaluate(student, test_loader, device)
        logger.log(epoch=epoch, **({"active_block": active} if sequential else {}),
                   **{k: float(v) / n for k, v in sums.items()},
                   **{f"acc_b{i}": a for i, a in enumerate(accs)},
                   acc=accs[-1], step_ms=1000 * sum(step_times) / len(step_times),
                   peak_mem_mb=peak, lr=sched.get_last_lr()[0])
    torch.save({"model": student.state_dict(), "cfg": cfg}, os.path.join(run_dir, "student.pt"))
    return accs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="key.subkey=value overrides")
    args = ap.parse_args()
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
