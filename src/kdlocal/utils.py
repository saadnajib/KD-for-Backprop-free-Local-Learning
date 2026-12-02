"""Small helpers: seeding, YAML configs with inheritance and CLI overrides, run logging, timing."""
import json
import os
import random
import subprocess
import time
from contextlib import contextmanager

import numpy as np
import torch
import yaml


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _load_yaml(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        cfg = deep_merge(_load_yaml(os.path.join(os.path.dirname(path), cfg.pop("base"))), cfg)
    return cfg


def load_config(path: str, overrides=None) -> dict:
    """Load a YAML config (`base:` inheritance), then apply `key.sub=value` overrides.

    Override values are parsed as YAML; missing nested sections are created. `name` defaults to
    the config file's stem.
    """
    cfg = _load_yaml(path)
    cfg.setdefault("name", os.path.splitext(os.path.basename(path))[0])
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override '{ov}' is not of the form key.sub=value")
        key, val = ov.split("=", 1)
        d = cfg
        *parents, last = key.split(".")
        for p in parents:
            if not isinstance(d.get(p), dict):
                d[p] = {}
            d = d[p]
        d[last] = yaml.safe_load(val)
    return cfg


class JsonlLogger:
    """One run directory: config.yaml, metrics.jsonl (one row per epoch), summary.json.

    A directory that already holds a finished run (summary.json) is never overwritten unless
    `overwrite` is set; metrics.jsonl always starts empty, so rows of different runs never mix.
    """

    def __init__(self, run_dir: str, cfg: dict, overwrite: bool = False):
        self.run_dir = run_dir
        self.path = os.path.join(run_dir, "metrics.jsonl")
        self.summary_path = os.path.join(run_dir, "summary.json")
        if os.path.exists(self.summary_path):
            if not overwrite:
                raise FileExistsError(
                    f"{run_dir} already contains a finished run (summary.json). Choose another "
                    "`name` / `seed` / `out_dir`, or pass overwrite=true to replace it.")
            os.remove(self.summary_path)
        os.makedirs(run_dir, exist_ok=True)
        open(self.path, "w").close()
        with open(os.path.join(run_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg, f)

    def log(self, **row):
        def fmt(v):
            return "n/a" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)
        print(" | ".join(f"{k}={fmt(v)}" for k, v in row.items()), flush=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def write_summary(self, summary: dict):
        with open(self.summary_path, "w") as f:
            json.dump(summary, f, indent=1)


@contextmanager
def timer(store: list, device):
    """Append the elapsed seconds of the block to `store` (synchronises CUDA before and after)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    yield
    if device.type == "cuda":
        torch.cuda.synchronize()
    store.append(time.perf_counter() - t)


def peak_memory_mb(device):
    """Peak allocated CUDA memory in MB since the last reset; None on CPU."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**20
    return None


def git_commit():
    """Short hash of the checkout this package lives in, or None (never raises)."""
    try:
        out = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None
