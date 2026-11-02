import json
import os
import random
import time
from contextlib import contextmanager

import numpy as np
import torch
import yaml


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str, overrides=None) -> dict:
    """Load YAML (with optional `base:` inheritance) and apply `a.b=c` overrides."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        base = load_config(os.path.join(os.path.dirname(path), cfg.pop("base")))
        cfg = deep_merge(base, cfg)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        d = cfg
        *parents, last = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(val)
    return cfg


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class JsonlLogger:
    def __init__(self, run_dir: str, cfg: dict):
        os.makedirs(run_dir, exist_ok=True)
        self.path = os.path.join(run_dir, "metrics.jsonl")
        with open(os.path.join(run_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg, f)

    def log(self, **row):
        print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in row.items()), flush=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")


@contextmanager
def timer(store: list, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    yield
    if device.type == "cuda":
        torch.cuda.synchronize()
    store.append(time.perf_counter() - t)


def peak_memory_mb(device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**20
    return float("nan")
