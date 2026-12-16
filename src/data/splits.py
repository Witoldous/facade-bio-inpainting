"""Fixed train/val/test split, stratified by mold amount and (optionally) grouped by building."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def strata(frac: float, bins=(0.05, 0.20)) -> str:
    if frac == 0:
        return "none"
    return "small" if frac < bins[0] else ("medium" if frac < bins[1] else "large")


def make_splits(rows: list[dict], fractions=(0.7, 0.15, 0.15), seed=2026,
                group_regex: str | None = None, bins=(0.05, 0.20)) -> dict[str, list[str]]:
    """rows: [{'stem':..., 'mold_frac':...}]. Returns {split: [stem, ...]}.

    With group_regex, whole groups (e.g. buildings) go to a single split;
    a group is stratified by the median mold fraction of its photos.
    """
    rng = np.random.default_rng(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        g = r["stem"]
        if group_regex:
            m = re.search(group_regex, r["stem"])
            g = m.group(1) if m and m.groups() else (m.group(0) if m else r["stem"])
        groups[g].append(r)

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for g, items in groups.items():
        by_stratum[strata(float(np.median([i["mold_frac"] for i in items])), bins)].append(g)

    out = {s: [] for s in SPLITS}
    for st in sorted(by_stratum):
        gs = sorted(by_stratum[st])
        rng.shuffle(gs)
        n = len(gs)
        n_val = int(round(n * fractions[1]))
        n_test = int(round(n * fractions[2]))
        parts = {"test": gs[:n_test], "val": gs[n_test:n_test + n_val], "train": gs[n_test + n_val:]}
        for s, glist in parts.items():
            for g in glist:
                out[s].extend(i["stem"] for i in groups[g])
    return {s: sorted(v) for s, v in out.items()}


def save_splits(splits: dict[str, list[str]], out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for s, stems in splits.items():
        (out_dir / f"{s}.txt").write_text("\n".join(stems) + "\n", encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def load_split(name: str, split_dir: Path) -> list[str]:
    p = Path(split_dir) / f"{name}.txt"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Run scripts/make_splits.py first")
    return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
