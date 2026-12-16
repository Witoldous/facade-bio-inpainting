"""Config loading: configs/data.yaml + optional overrides from configs/local.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else REPO_ROOT / "configs" / "data.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    local = path.parent / "local.yaml"
    if local.exists():
        cfg = _merge(cfg, yaml.safe_load(local.read_text(encoding="utf-8")) or {})
    for key in ("processed_dir", "benchmarks_dir", "results_dir", "splits_dir"):
        p = Path(cfg[key])
        cfg[key] = p if p.is_absolute() else REPO_ROOT / p
    return cfg
