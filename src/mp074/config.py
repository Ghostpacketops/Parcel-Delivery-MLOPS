"""Read settings from params.yaml (the single place where paths and settings live)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_params(path=None):
    p = Path(path) if path else ROOT / "params.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def abs_path(rel):
    """Turn a path from params.yaml (relative to the repo root) into an absolute Path."""
    return ROOT / rel
