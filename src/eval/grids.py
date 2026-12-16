"""Comparison grids: row = sample, columns = input with mask, [original], models."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def overlay(image, mask, color=(255, 0, 255), alpha=0.55):
    out = image.astype(np.float32).copy()
    out[mask] = out[mask] * (1 - alpha) + np.array(color, np.float32) * alpha
    return out.astype(np.uint8)


def pick_samples(df, n_per_bin=2, seed=0) -> list[str]:
    """Fixed sample selection: n from each size bin."""
    ids = []
    for b in ("small", "medium", "large"):
        g = df[df["bin"] == b]
        ids += g.sample(n=min(n_per_bin, len(g)), random_state=seed)["id"].tolist()
    return ids


def save_grid(rows: list[dict], columns: list[str], path: Path, title: str = "", scores=None, thumb_w=384):
    """rows: [{'id':..., 'cells': {column: HxWx3 image}}]; scores: {(id, column): 'text'}"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nr, nc = len(rows), len(columns)
    fig, axes = plt.subplots(nr, nc, figsize=(nc * thumb_w / 100, nr * thumb_w * 0.75 / 100 + 0.4), squeeze=False)
    for i, r in enumerate(rows):
        for j, c in enumerate(columns):
            ax = axes[i, j]
            img = r["cells"].get(c)
            if img is not None:
                ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(c, fontsize=10)
            if j == 0:
                ax.set_ylabel(r["id"], fontsize=7)
            if scores and (r["id"], c) in scores:
                ax.set_xlabel(scores[(r["id"], c)], fontsize=8)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
