import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml


class PipelineError(RuntimeError):
    """A user-fixable problem (missing file, failed check). Printed without a traceback."""


def load_config(path):
    path = Path(path)
    if not path.exists():
        raise PipelineError(f"Config file not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_root"] = str(path.resolve().parent)
    return cfg


def p(cfg, key):
    """Resolve a path from cfg['paths'] relative to the config file's folder."""
    return Path(cfg["_root"]) / cfg["paths"][key]


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def rng(seed: int, salt: str = "") -> np.random.Generator:
    """Independent, reproducible generator per purpose (salt), so adding a step never shifts another."""
    h = int(hashlib.sha256(f"{seed}:{salt}".encode()).hexdigest()[:16], 16)
    return np.random.default_rng(h)


def sha(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")


def read_csv(path, **kw):
    import pandas as pd
    path = Path(path)
    if not path.exists():
        raise PipelineError(f"File not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False, **kw)
