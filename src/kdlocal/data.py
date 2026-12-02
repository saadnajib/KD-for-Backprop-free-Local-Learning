"""Dataset loaders. CIFAR-10/100 for the main experiments, FakeData for smoke tests."""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "fake": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),  # ToTensor only
}
NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "fake": 10}


def _subset(ds, n, seed):
    """First `n` indices of a fixed random permutation (seeded); None or n >= len -> full set."""
    if n is None or n >= len(ds):
        return ds
    perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))
    return Subset(ds, perm[:n].tolist())


def get_loaders(name, root="./data", batch_size=128, num_workers=4, image_size=32,
                train_subset=None, test_subset=None, download=True, seed=0):
    """Return (train_loader, test_loader, num_classes).

    `image_size` > 32 upsamples CIFAR (Resize before the crop); the teacher normally resizes
    on the GPU instead (see `InputAdapter`), so runs keep image_size=32.
    """
    name = name.lower()
    if name not in NUM_CLASSES:
        raise ValueError(f"unknown dataset '{name}', choose from {sorted(NUM_CLASSES)}")
    if name == "fake":
        tf = transforms.ToTensor()
        train = datasets.FakeData(256, (3, image_size, image_size), 10, transform=tf)
        test = datasets.FakeData(128, (3, image_size, image_size), 10, transform=tf,
                                 random_offset=1)
    else:
        norm = transforms.Normalize(*STATS[name])
        resize = [transforms.Resize(image_size)] if image_size != 32 else []
        train_tf = transforms.Compose(resize + [
            transforms.RandomCrop(image_size, padding=image_size // 8),
            transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
        test_tf = transforms.Compose(resize + [transforms.ToTensor(), norm])
        cls = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
        train = cls(root, train=True, download=download, transform=train_tf)
        test = cls(root, train=False, download=download, transform=test_tf)

    train, test = _subset(train, train_subset, seed), _subset(test, test_subset, seed)
    pin = torch.cuda.is_available()
    return (DataLoader(train, batch_size, shuffle=True, num_workers=num_workers,
                       pin_memory=pin, drop_last=len(train) > batch_size),
            DataLoader(test, batch_size, shuffle=False, num_workers=num_workers,
                       pin_memory=pin),
            NUM_CLASSES[name])
