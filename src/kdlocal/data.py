"""Dataset loaders. CIFAR-10/100 for the main experiments, FakeData for smoke tests."""
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}
NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "fake": 10}


def get_loaders(name: str, root: str = "./data", batch_size: int = 128,
                num_workers: int = 4, image_size: int = 32):
    """Return (train_loader, test_loader, num_classes).

    `image_size` > 32 upsamples CIFAR, needed when the teacher is an
    ImageNet-pretrained ViT that expects 224x224 inputs.
    """
    name = name.lower()
    if name == "fake":
        tf = transforms.ToTensor()
        train = datasets.FakeData(256, (3, image_size, image_size), 10, transform=tf)
        test = datasets.FakeData(128, (3, image_size, image_size), 10, transform=tf,
                                 random_offset=1)
    else:
        mean, std = _STATS[name]
        resize = [transforms.Resize(image_size)] if image_size != 32 else []
        train_tf = transforms.Compose(resize + [
            transforms.RandomCrop(image_size, padding=image_size // 8),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), transforms.Normalize(mean, std)])
        test_tf = transforms.Compose(resize + [transforms.ToTensor(),
                                               transforms.Normalize(mean, std)])
        cls = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
        train = cls(root, train=True, download=True, transform=train_tf)
        test = cls(root, train=False, download=True, transform=test_tf)

    pin = torch.cuda.is_available()
    return (DataLoader(train, batch_size, shuffle=True, num_workers=num_workers,
                       pin_memory=pin, drop_last=True),
            DataLoader(test, batch_size, shuffle=False, num_workers=num_workers,
                       pin_memory=pin),
            NUM_CLASSES[name])
