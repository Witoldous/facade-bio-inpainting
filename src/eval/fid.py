"""FID and KID on InceptionV3 features (pytorch-fid, pool3, 2048 dims).

With a few hundred images FID is biased (it depends on the sample count), so
models are compared only at the same number of images, and KID is reported as
well, since it is unbiased and better suited to small sets.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy import linalg


class InceptionFeatures:
    def __init__(self, device: str | None = None, batch_size: int = 16):
        from pytorch_fid.inception import InceptionV3
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(self.device).eval()
        self.bs = batch_size

    @torch.no_grad()
    def __call__(self, images) -> np.ndarray:
        """images: iterable of HxWx3 uint8 (orientation may vary)."""
        feats, batch, shape = [], [], None
        def flush():
            x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float().div(255).to(self.device)
            feats.append(self.model(x)[0].squeeze(-1).squeeze(-1).cpu().numpy())
            batch.clear()
        for img in images:
            if shape is not None and img.shape != shape and batch:
                flush()
            shape = img.shape
            batch.append(img)
            if len(batch) == self.bs:
                flush()
        if batch:
            flush()
        return np.concatenate(feats).astype(np.float64)


def _sqrtm(a):
    r = linalg.sqrtm(a)  # works with both old (disp=True) and new scipy versions
    return r[0] if isinstance(r, tuple) else r


def fid_from_feats(f1: np.ndarray, f2: np.ndarray) -> float:
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = _sqrtm(s1.dot(s2))
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = _sqrtm((s1 + off).dot(s2 + off))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def kid_from_feats(f1: np.ndarray, f2: np.ndarray, n_subsets=100, subset_size=100, seed=0):
    """KID (MMD^2 with a cubic polynomial kernel): mean and std over subsets."""
    rng = np.random.default_rng(seed)
    d = f1.shape[1]
    m = min(subset_size, len(f1), len(f2))
    vals = []
    for _ in range(n_subsets):
        x = f1[rng.choice(len(f1), m, replace=False)]
        y = f2[rng.choice(len(f2), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def cached_features(extractor: InceptionFeatures, key_items: list[str], loader, cache_dir: Path) -> np.ndarray:
    """Reference-set features, computed once and cached on disk."""
    h = hashlib.sha1("\n".join(key_items).encode()).hexdigest()[:16]
    p = cache_dir / f"inception_{h}.npy"
    if p.exists():
        return np.load(p)
    f = extractor(loader())
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(p, f)
    return f
