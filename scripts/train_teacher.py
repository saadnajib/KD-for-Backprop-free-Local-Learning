"""Fine-tune (or train) the teacher on the target dataset and save a checkpoint with `meta`
that `kdlocal.models.build_teacher({"checkpoint": ...}, ...)` can rebuild.

    # baseline T: ImageNet-pretrained torchvision ResNet-50, fine-tuned on CIFAR-10 at 224x224
    python scripts/train_teacher.py --arch resnet50 --source torchvision --weights DEFAULT \
        --dataset cifar10 --epochs 15 --lr 0.01 --amp

    # CIFAR-stem ResNet trained from scratch at 32x32
    python scripts/train_teacher.py --arch resnet50 --source cifar --weights none --epochs 200 --lr 0.1

Data always comes at 32x32 normalised with the dataset statistics (the student view); the model sees
`adapter(x)` (GPU-side resize + re-normalisation), exactly the path `Teacher.forward` uses later.
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kdlocal.data import get_loaders  # noqa: E402
from kdlocal.models.teacher import build_teacher_model, head_module  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--source", choices=["torchvision", "timm", "cifar"], default="torchvision")
    ap.add_argument("--weights", default="DEFAULT", help="DEFAULT, an enum name such as IMAGENET1K_V1, or none")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--image-size", type=int, default=None, help="teacher input size (default: source default)")
    ap.add_argument("--linear-probe", action="store_true", help="train only the new head, backbone frozen")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--train-subset", type=int, default=None)
    ap.add_argument("--test-subset", type=int, default=None)
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    return ap.parse_args(argv)


@torch.no_grad()
def evaluate(model, adapter, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        correct += (model(adapter(x)).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / max(total, 1)


def main(argv=None) -> str:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = args.amp and device.type == "cuda"

    train_loader, test_loader, n_cls = get_loaders(
        args.dataset, root=args.data_root, batch_size=args.batch_size, num_workers=args.num_workers,
        image_size=32, train_subset=args.train_subset, test_subset=args.test_subset, seed=args.seed)
    model, adapter, meta = build_teacher_model(args.arch, n_cls, args.source, weights=args.weights,
                                               image_size=args.image_size, data=args.dataset.lower())
    model.to(device)
    adapter.to(device)

    if args.linear_probe:
        for p in model.parameters():
            p.requires_grad_(False)
        params = list(head_module(model).parameters())
        for p in params:
            p.requires_grad_(True)
    else:
        params = list(model.parameters())
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"teacher_{args.arch}_{args.dataset}.pt")
    for ep in range(args.epochs):
        model.train(not args.linear_probe)  # linear probe: frozen BatchNorm statistics
        loss_sum, n = torch.zeros((), device=device), 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = F.cross_entropy(model(adapter(x)), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.detach()
            n += 1
        acc = evaluate(model, adapter, test_loader, device)
        print(f"epoch {ep} loss {loss_sum.item() / max(n, 1):.4f} test_acc {acc:.2f}", flush=True)
        torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "meta": meta, "test_acc": acc, "epochs": ep + 1, "args": vars(args)}, path)
    print("saved", path)
    return path


if __name__ == "__main__":
    main()
