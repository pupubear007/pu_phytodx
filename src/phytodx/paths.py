"""Where things live. Everything is in visible folders inside the project (nothing in a hidden
.cache): data/ (datasets), model/ (model weights), cache/ (embeddings), results/, log/.
Set PHYTODX_HOME to keep them somewhere else (for example on scratch space on a cluster)."""
from __future__ import annotations

import os
from pathlib import Path


def root() -> Path:
    env = os.environ.get("PHYTODX_HOME")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve().parents[2]          # the repo, when run from a checkout
    return here if (here / "pyproject.toml").is_file() else Path.home() / "pu_phytodx"


def _dir(name: str) -> Path:
    p = root() / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir() -> Path:
    return _dir("data")


def index_dir() -> Path:
    return _dir("data/index")


def model_dir() -> Path:
    return _dir("model")


def emb_dir() -> Path:
    return _dir("cache/embeddings")


def results_dir() -> Path:
    return _dir("results")


def log_dir() -> Path:
    return _dir("log")
