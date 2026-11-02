"""Train / fine-tune the teacher on the target dataset and save a checkpoint
that `build_teacher(..., checkpoint=...)` can load.

    # CNN teacher (homogeneous setting), trained from scratch on CIFAR
    python scripts/train_teacher.py --arch resnet50 --dataset cifar10 --epochs 200

    # ViT teacher (heterogeneous setting), fine-tuned from ImageNet weights
    python scripts/train_teacher.py --arch vit_small_patch16_224 --dataset cifar10 \
        --epochs 10 --lr 0.01 --image-size 224
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kdlocal.data import get_loaders  # noqa: E402
from kdlocal.models.teacher import build_cifar_resnet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--image-size", type=int, default=32)
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader, n_cls = get_loaders(args.dataset, batch_size=args.batch_size,
                                                   image_size=args.image_size)
    if args.arch.startswith("resnet"):
        model = build_cifar_resnet(args.arch, n_cls)
    else:
        import timm
        model = timm.create_model(args.arch, pretrained=True, num_classes=n_cls)
    model.to(device)

    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(train_loader))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"teacher_{args.arch}_{args.dataset}.pt")
    for ep in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval(); correct = total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item(); total += y.numel()
        print(f"epoch {ep} loss {loss.item():.3f} test_acc {100 * correct / total:.2f}", flush=True)
        torch.save({"model": model.state_dict(), "arch": args.arch}, path)
    print("saved", path)


if __name__ == "__main__":
    main()
