import torch
from torch.utils.data import Subset

from kdlocal.data import NUM_CLASSES, STATS, get_loaders


def test_stats_keys():
    for d in (STATS, NUM_CLASSES):
        assert {"cifar10", "cifar100", "fake"} <= set(d)
    assert STATS["fake"] == ((0, 0, 0), (1, 1, 1))
    assert NUM_CLASSES == {"cifar10": 10, "cifar100": 100, "fake": 10}


def test_fake_loaders_shapes():
    tr, te, n = get_loaders("fake", batch_size=16, num_workers=0)
    assert n == 10 and len(tr.dataset) == 256 and len(te.dataset) == 128
    x, y = next(iter(tr))
    assert x.shape == (16, 3, 32, 32) and x.dtype == torch.float32
    assert y.min() >= 0 and y.max() < 10
    assert tr.drop_last and not te.drop_last


def test_fake_image_size():
    tr, te, _ = get_loaders("fake", batch_size=8, num_workers=0, image_size=48)
    assert next(iter(tr))[0].shape == (8, 3, 48, 48)
    assert next(iter(te))[0].shape == (8, 3, 48, 48)


def test_subsets():
    tr, te, _ = get_loaders("fake", batch_size=8, num_workers=0, train_subset=40, test_subset=20, seed=3)
    assert isinstance(tr.dataset, Subset) and len(tr.dataset) == 40 and len(te.dataset) == 20
    tr2, te2, _ = get_loaders("fake", batch_size=8, num_workers=0, train_subset=40, test_subset=20, seed=3)
    assert tr.dataset.indices == tr2.dataset.indices and te.dataset.indices == te2.dataset.indices
    tr3, _, _ = get_loaders("fake", batch_size=8, num_workers=0, train_subset=40, seed=4)
    assert tr3.dataset.indices != tr.dataset.indices
    full, _, _ = get_loaders("fake", batch_size=8, num_workers=0, train_subset=10_000)
    assert len(full.dataset) == 256


def test_small_train_set_keeps_last_batch():
    tr, _, _ = get_loaders("fake", batch_size=64, num_workers=0, train_subset=50)
    assert not tr.drop_last and sum(len(y) for _, y in tr) == 50
