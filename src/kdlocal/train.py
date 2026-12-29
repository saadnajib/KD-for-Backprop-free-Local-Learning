"""Train a student end-to-end or with gradient-isolated local losses, with or without a teacher.

    python -m kdlocal.train --config configs/local_kd_logits.yaml seed=1 kd.logit.weight=0.5

Modes (cfg.mode):
  e2e        end-to-end backprop, labels only                          (upper-bound baseline)
  e2e_kd     end-to-end backprop + teacher signals                     (the fair KD upper bound)
  local      gradient-isolated blocks, each with its own label loss    (Nøkland & Eidnes / DGL)
  local_kd   gradient-isolated blocks + teacher signals per block

The per-block loss is the same object in all four modes (kdlocal.losses.LocalKDLoss); the modes
differ only in whether gradients may cross block boundaries. `e2e.heads` / `local.heads` name the
blocks whose auxiliary head receives the label / logit loss with gradient into the backbone; the
other heads are trained as probes on detached features so that every `acc_b*` is meaningful.

Schedules for local modes (cfg.schedule):
  simultaneous  every block is updated on every batch (decoupled greedy learning)
  sequential    block k is trained for `epochs_per_block` epochs, then frozen

In local modes each block calls backward() immediately, so only one block's graph is alive at a
time. `peak_mem_mb` and `step_ms` include the teacher's forward pass (also reported as `teacher_ms`).
"""
import argparse
import os
import statistics
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .data import get_loaders
from .losses import LocalKDLoss
from .models import build_student, build_teacher, count_params, teacher_accuracy
from .utils import JsonlLogger, git_commit, load_config, peak_memory_mb, set_seed, timer

MODES = ("e2e", "e2e_kd", "local", "local_kd")
SCHEDULES = ("simultaneous", "sequential")


@dataclass
class Plan:
    """Everything `validate_config` derives from a config."""
    loss_fn: LocalKDLoss
    heads: list          # blocks whose aux head gets the label / logit loss with gradient
    probes: bool
    e2e: bool
    kd: bool
    sequential: bool


def _resolve_heads(spec, n_blocks: int, where: str) -> list:
    if spec == "all":
        return list(range(n_blocks))
    if spec == "last":
        return [n_blocks - 1]
    if isinstance(spec, (list, tuple)) and spec:
        out = []
        for i in spec:
            i = int(i)
            if not -n_blocks <= i < n_blocks:
                raise ValueError(f"{where}: block index {i} out of range for {n_blocks} blocks")
            out.append(i % n_blocks)
        return sorted(set(out))
    raise ValueError(f"{where} must be 'all', 'last' or a non-empty list of block indices, got {spec!r}")


def validate_config(cfg: dict, n_blocks: int, num_classes: int = 10) -> Plan:
    """Build the loss and check the whole configuration. Needs neither data nor a teacher.

    Raises ValueError for anything that would silently train something other than what the
    config name says (wrong mode, missing teacher, a block without any training signal, ...).
    """
    mode = cfg.get("mode")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    e2e, kd = mode.startswith("e2e"), mode.endswith("_kd")
    schedule = cfg.get("schedule", "simultaneous")
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")

    if (cfg.get("optim") or {}).get("name", "sgd") not in OPTIMIZERS:
        raise ValueError(f"optim.name must be one of {OPTIMIZERS}, got {cfg['optim'].get('name')!r}")

    loss_fn = LocalKDLoss(cfg.get("kd"), cfg.get("local"), num_classes).resolve(n_blocks)
    e2e_cfg, local_cfg = cfg.get("e2e") or {}, cfg.get("local") or {}
    unknown = set(e2e_cfg) - {"heads", "probes"}
    if unknown:
        raise ValueError(f"unknown key(s) {sorted(unknown)} in 'e2e'; allowed: ['heads', 'probes']")
    section, default_heads = (e2e_cfg, "last") if e2e else (local_cfg, "all")
    heads = _resolve_heads(section.get("heads", default_heads), n_blocks, f"{'e2e' if e2e else 'local'}.heads")
    probes = bool(section.get("probes", True))
    if n_blocks - 1 not in heads:
        raise ValueError("the last block must be in `heads`: the network's output head needs the label loss")

    if kd:
        if not loss_fn.uses_teacher:
            raise ValueError(f"mode={mode} but every kd weight is 0; set kd.logit / kd.hint / "
                             "kd.attention / kd.sp, or use the mode without '_kd'")
        teacher = cfg.get("teacher") or {}
        if not (teacher.get("checkpoint") or teacher.get("allow_random")):
            raise ValueError(f"mode={mode} needs teacher.checkpoint (create it with scripts/train_teacher.py)")
    elif loss_fn.uses_teacher:
        raise ValueError(f"kd weights are set but mode={mode}; use mode={mode}_kd")

    if e2e:
        if loss_fn.sim_weight > 0:
            raise ValueError("local.sim_weight is a local-learning loss; it cannot be used in an e2e mode")
        if schedule == "sequential":
            raise ValueError("schedule=sequential only exists for local modes")
    else:
        starved = [k for k in range(n_blocks) if k not in heads and not (kd and loss_fn.has_feature_terms(k))]
        if starved:
            raise ValueError(f"local mode: block(s) {starved} are not in local.heads and receive no teacher "
                             "feature term, so they would get no training signal")
    return Plan(loss_fn, heads, probes, e2e, kd, schedule == "sequential" and not e2e)


def _student_sizes(student, feature_map: dict, feats, image_size: int) -> list:
    """Spatial size each teacher feature is compared at; None if student blocks of different sizes share it."""
    was_training = student.training
    student.eval()                             # no BatchNorm statistics update from the dummy batch
    with torch.no_grad():
        dev = next(student.parameters()).device
        maps = student.forward_features(torch.zeros(2, 3, image_size, image_size, device=dev))
    student.train(was_training)
    sizes = [None] * len(feats)
    for j, f in enumerate(feats):
        used = {tuple(min(a, b) for a, b in zip(maps[k].shape[-2:], f.shape[-2:]))
                for k, i in feature_map.items() if i == j}
        if len(used) == 1:
            sizes[j] = used.pop()
    return sizes


def setup_teacher(cfg: dict, loss_fn: LocalKDLoss, student, num_classes: int, data_name: str,
                  image_size: int, device):
    """Build the frozen teacher and attach the hint projectors it requires to the student."""
    t_cfg = dict(cfg["teacher"])
    if not loss_fn.uses_features:
        t_cfg["feature_layers"] = []          # logit-only KD: do not keep feature maps alive
    teacher = build_teacher(t_cfg, num_classes, data_name).to(device)
    loss_fn.validate_teacher(len(teacher.feature_layers))
    if teacher.feature_layers:
        _, feats = teacher(torch.zeros(2, 3, image_size, image_size, device=device))
        if loss_fn.needs_projector:
            for k, j in loss_fn.feature_map.items():
                student.blocks[k].attach_hint_projector(feats[j].shape[1])
        if not loss_fn.sp_weight:             # similarity-preserving KD uses the full-size map
            teacher.limit_sizes(_student_sizes(student, loss_fn.feature_map, feats, image_size))
    return teacher


OPTIMIZERS = ("sgd", "adam")


def make_optimizer(params, cfg: dict, steps: int):
    """SGD (Nesterov momentum) or Adam, with a cosine schedule over `steps` optimisation steps.

    Adam exists for the predsim baseline: Nøkland & Eidnes weight the classifier loss by 0.01, which
    only works with a scale-invariant optimizer.
    """
    name = cfg.get("name", "sgd")
    if name == "sgd":
        opt = torch.optim.SGD(params, lr=cfg["lr"], momentum=cfg.get("momentum", 0.9),
                              weight_decay=cfg.get("weight_decay", 5e-4), nesterov=True)
    elif name == "adam":
        opt = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    else:
        raise ValueError(f"optim.name must be one of {OPTIMIZERS}, got {name!r}")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    return opt, sched


def _block_loss(loss_fn, k, block, h, y, t_logits, t_feats, is_head: bool, probes: bool):
    """Loss of block k. Non-head blocks get feature terms only, plus a probe on detached features."""
    if is_head:
        return loss_fn(k, block, h, block.aux_head(h), y, t_logits, t_feats)
    loss, parts = loss_fn(k, block, h, None, y, t_logits, t_feats, logit_terms=False)
    if probes:
        probe = F.cross_entropy(block.aux_head(h.detach()), y)
        loss, parts["probe"] = loss + probe, probe.detach()
    return loss, parts


def local_step(student, loss_fn, x, y, t_logits=None, t_feats=None, active=None, heads=None, probes=True):
    """One gradient-isolated pass (no optimizer step): every block's input is detached and its loss
    is back-propagated immediately. With `active` (sequential schedule) blocks < active run frozen
    and blocks > active are skipped. `heads=None` means every block has a label / logit loss."""
    parts, h = {}, x
    for k, block in enumerate(student.blocks):
        if active is not None and k > active:
            break
        if active is not None and k < active:
            with torch.no_grad():
                h = block(h)
            continue
        h = block(h.detach())
        loss, p = _block_loss(loss_fn, k, block, h, y, t_logits, t_feats, heads is None or k in heads, probes)
        loss.backward()
        parts.update({f"b{k}_{name}": v for name, v in p.items()})
    return parts


def e2e_step(student, loss_fn, x, y, t_logits=None, t_feats=None, heads=None, probes=True):
    """One end-to-end pass (no optimizer step): the same per-block losses, summed, one backward.
    `heads=None` means only the last block's head carries the label / logit loss."""
    feats = student.forward_features(x)
    heads = [len(feats) - 1] if heads is None else heads
    total, parts = 0, {}
    for k, (block, h) in enumerate(zip(student.blocks, feats)):
        loss, p = _block_loss(loss_fn, k, block, h, y, t_logits, t_feats, k in heads, probes)
        total = total + loss
        parts.update({f"b{k}_{name}": v for name, v in p.items()})
    total.backward()
    return parts


def set_block_modes(student, active):
    """Sequential schedule: blocks that are already trained stay in eval mode (fixed BN statistics)."""
    student.train()
    if active is not None:
        for b in student.blocks[:active]:
            b.eval()


@torch.no_grad()
def evaluate(student, loader, device) -> list:
    """Test accuracy (%) of every auxiliary head."""
    was_student, was_blocks = student.training, [b.training for b in student.blocks]
    student.eval()
    correct, total = None, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        c = torch.stack([(o.argmax(1) == y).sum() for o in student.forward_all_heads(x)]).cpu()
        correct = c if correct is None else correct + c
        total += y.numel()
    student.train(was_student)
    for b, mode in zip(student.blocks, was_blocks):      # keep frozen blocks of the sequential schedule in eval
        b.train(mode)
    return (correct.float() / total * 100).tolist()


def train(cfg: dict) -> dict:
    """Run one experiment and return its summary (also written to summary.json)."""
    seed = cfg.get("seed", 0)
    set_seed(seed)
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    d, s = cfg["data"], cfg["student"]
    data_name, image_size = d["name"].lower(), d.get("image_size", 32)
    train_loader, test_loader, n_cls = get_loaders(
        data_name, d.get("root", "./data"), d.get("batch_size", 128), d.get("num_workers", 4), image_size,
        train_subset=d.get("train_subset"), test_subset=d.get("test_subset"))
    student = build_student(s["arch"], n_cls, s.get("aux_hidden", 256), **(s.get("kwargs") or {}))
    n_blocks = len(student.blocks)
    plan = validate_config(cfg, n_blocks, n_cls)
    loss_fn, mode = plan.loss_fn, cfg["mode"]

    name = cfg.get("name") or mode
    run_dir = os.path.join(cfg.get("out_dir", "runs"), f"{data_name}_{s['arch']}", name, f"seed{seed}")
    logger = JsonlLogger(run_dir, cfg, overwrite=bool(cfg.get("overwrite")))

    # Everything that is trained must exist before the optimizer is created.
    teacher, teacher_acc = None, None
    if plan.kd:
        teacher = setup_teacher(cfg, loss_fn, student, n_cls, data_name, image_size, device)
    if loss_fn.needs_sim_head:
        for k in plan.heads:
            student.blocks[k].attach_sim_head()
    student.to(device)
    if teacher is not None:
        teacher_acc = teacher_accuracy(teacher, test_loader, device)
    params = count_params(student)

    epb = cfg.get("epochs_per_block", 1)
    epochs = epb * n_blocks if plan.sequential else cfg["epochs"]
    steps = len(train_loader)
    if not plan.sequential:
        opt, sched = make_optimizer(student.parameters(), cfg["optim"], epochs * steps)

    print(f"run={run_dir} device={device} mode={mode} schedule={cfg.get('schedule', 'simultaneous')} "
          f"blocks={n_blocks} heads={plan.heads} params={params['inference'] / 1e6:.2f}M "
          f"(training {params['training'] / 1e6:.2f}M)"
          + (f" teacher={teacher.meta.get('name')} teacher_acc={teacher_acc:.2f}" if teacher is not None else ""),
          flush=True)

    rows, start = [], time.perf_counter()
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        active = epoch // epb if plan.sequential else None
        if plan.sequential and epoch % epb == 0:
            # a fresh optimizer and a full cosine cycle per block (otherwise later blocks train at LR ~ 0)
            opt, sched = make_optimizer(student.blocks[active].parameters(), cfg["optim"], epb * steps)
        set_block_modes(student, active)
        step_times, teacher_times, sums, n = [], [], {}, 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with timer(step_times, device):
                t_logits = t_feats = None
                if teacher is not None:
                    with timer(teacher_times, device):
                        t_logits, t_feats = teacher(x)
                opt.zero_grad(set_to_none=True)
                if plan.e2e:
                    parts = e2e_step(student, loss_fn, x, y, t_logits, t_feats, plan.heads, plan.probes)
                else:
                    parts = local_step(student, loss_fn, x, y, t_logits, t_feats, active, plan.heads, plan.probes)
                opt.step()
                sched.step()
            for key, v in parts.items():
                sums[key] = sums.get(key, 0.0) + v
            n += 1
        peak = peak_memory_mb(device)          # training-step peak (teacher included), read before evaluation
        accs = evaluate(student, test_loader, device)
        row = dict(epoch=epoch, **({"active_block": active} if plan.sequential else {}),
                   **{key: float(v) / n for key, v in sums.items()},
                   **{f"acc_b{i}": a for i, a in enumerate(accs)}, acc=accs[-1],
                   step_ms=1000 * sum(step_times) / len(step_times),
                   teacher_ms=1000 * sum(teacher_times) / len(teacher_times) if teacher_times else 0.0,
                   peak_mem_mb=peak, lr=sched.get_last_lr()[0], epoch_time_s=time.perf_counter() - epoch_start)
        logger.log(**row)
        rows.append(row)

    peaks = [r["peak_mem_mb"] for r in rows if r["peak_mem_mb"] is not None]
    summary = dict(
        name=name, mode=mode, seed=seed, dataset=data_name, student=s["arch"],
        schedule=cfg.get("schedule", "simultaneous"), epochs=epochs,
        acc=rows[-1]["acc"], acc_blocks=[rows[-1][f"acc_b{i}"] for i in range(n_blocks)],
        best_acc=max(r["acc"] for r in rows),
        teacher_acc=teacher_acc, teacher=teacher.meta if teacher is not None else None,
        params_inference_m=params["inference"] / 1e6, params_training_m=params["training"] / 1e6,
        step_ms=statistics.median(r["step_ms"] for r in rows),
        teacher_ms=statistics.median(r["teacher_ms"] for r in rows),
        peak_mem_mb=max(peaks) if peaks else None, train_time_s=time.perf_counter() - start,
        git_commit=git_commit(), config=cfg)
    torch.save({"model": student.state_dict(), "config": cfg}, os.path.join(run_dir, "student.pt"))
    logger.write_summary(summary)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="key.sub=value overrides (values parsed as YAML)")
    args = ap.parse_args(argv)
    summary = train(load_config(args.config, args.overrides))
    print(f"done: acc={summary['acc']:.2f} acc_blocks={[round(a, 2) for a in summary['acc_blocks']]}")


if __name__ == "__main__":
    main()
