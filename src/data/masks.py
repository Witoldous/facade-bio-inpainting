"""Mask generator: synthetic training masks and masks for the fixed test sets.

Masks are placed only on the healthy part of the facade (outside the dilated
mold mask), so the original under the mask is known and can serve as the
training target and as the evaluation reference.

Three shape kinds:
  * gt     - the shape of a mold mask from another photo (rescaled, flipped, shifted),
  * blob   - a cluster of ellipses with a blurred edge (looks like stains),
  * brush  - brush strokes (standard in the literature, e.g. LaMa).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

SIZE_BINS = ("small", "medium", "large")
# area ranges (fraction of the image) from which the target mask size is drawn
BIN_RANGES = {"small": (0.01, 0.05), "medium": (0.05, 0.20), "large": (0.20, 0.40)}


def size_bin(frac: float, bins=(0.05, 0.20)) -> str:
    """small < 5% <= medium < 20% <= large"""
    return "small" if frac < bins[0] else ("medium" if frac < bins[1] else "large")


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask.astype(bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def erode(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask.astype(bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.erode(mask.astype(np.uint8), k).astype(bool)


# ---------------------------------------------------------------------------
# shapes
# ---------------------------------------------------------------------------
def brush_mask(rng: np.random.Generator, H: int, W: int, target: float) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    s = min(H, W)
    for _ in range(40):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        w = int(rng.integers(max(4, s // 30), max(6, int(s * (0.04 + 0.12 * math.sqrt(target))))))
        for _ in range(int(rng.integers(3, 9))):
            a = rng.uniform(0, 2 * math.pi)
            ln = int(rng.integers(s // 16, s // 4))
            nx = int(np.clip(x + ln * math.cos(a), 0, W - 1))
            ny = int(np.clip(y + ln * math.sin(a), 0, H - 1))
            cv2.line(m, (x, y), (nx, ny), 1, w)
            cv2.circle(m, (nx, ny), w // 2, 1, -1)
            x, y = nx, ny
        if m.mean() >= target:
            break
    return m.astype(bool)


def blob_mask(rng: np.random.Generator, H: int, W: int, target: float) -> np.ndarray:
    m = np.zeros((H, W), np.float32)
    cx, cy = rng.uniform(0.15, 0.85) * W, rng.uniform(0.15, 0.85) * H
    r0 = math.sqrt(target * H * W / math.pi)
    for _ in range(60):
        c = (int(cx + rng.normal(0, r0 * 0.7)), int(cy + rng.normal(0, r0 * 0.7)))
        ax = (max(3, int(r0 * rng.uniform(0.25, 0.7))), max(3, int(r0 * rng.uniform(0.2, 0.6))))
        cv2.ellipse(m, c, ax, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        if m.mean() >= target:
            break
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, r0 * 0.08))
    m += rng.normal(0, 0.08, m.shape).astype(np.float32)  # ragged edge
    m = cv2.GaussianBlur(m, (0, 0), 1.5)
    return m > 0.5


def gt_shape_mask(rng: np.random.Generator, H: int, W: int, target: float, bank: list[np.ndarray]):
    """A GT mask shape from the bank, rescaled to cover about `target` of the image area."""
    src = bank[int(rng.integers(len(bank)))]
    area = src.sum()
    if area == 0:
        return None
    s = math.sqrt(target * H * W / area)
    h, w = max(4, round(src.shape[0] * s)), max(4, round(src.shape[1] * s))
    if h > H or w > W:  # the shape does not fit in the image
        f = min(H / h, W / w)
        h, w = max(4, int(h * f)), max(4, int(w * f))
    m = cv2.resize(src.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    if rng.random() < 0.5:
        m = m[:, ::-1]
    if rng.random() < 0.5:
        m = m[::-1]
    out = np.zeros((H, W), bool)
    y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
    out[y:y + h, x:x + w] = m
    return out


def build_shape_bank(molds: list[np.ndarray], min_frac=0.002, max_items=2000) -> list[np.ndarray]:
    """Shape bank: mold masks from the TRAINING split, cropped to their bounding box."""
    bank = []
    for mold in molds:
        if mold.mean() < min_frac:
            continue
        ys, xs = np.nonzero(mold)
        bank.append(mold[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy())
        if len(bank) >= max_items:
            break
    return bank


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------
@dataclass
class MaskGenerator:
    """Samples a mask on the healthy part of a photo.

    kinds/kind_p  - shape kinds and their probabilities,
    bin_p         - size-bin probabilities (small/medium/large),
    mold_dilate   - how many px to dilate the mold before treating the rest as healthy,
    max_overlap   - allowed fraction of the mask lying on (dilated) mold.
    """
    bank: list[np.ndarray] = field(default_factory=list)
    kinds: tuple[str, ...] = ("gt", "blob", "brush")
    kind_p: tuple[float, ...] = (0.4, 0.3, 0.3)
    bin_p: tuple[float, float, float] = (0.4, 0.4, 0.2)
    mold_dilate: int = 8
    max_overlap: float = 0.0
    tries: int = 60
    bins: tuple[float, float] = (0.05, 0.20)

    def _shape(self, rng, kind, H, W, target):
        if kind == "gt" and self.bank:
            return gt_shape_mask(rng, H, W, target, self.bank)
        if kind == "blob":
            return blob_mask(rng, H, W, target)
        return brush_mask(rng, H, W, target)

    def sample(self, rng: np.random.Generator, mold: np.ndarray, want_bin: str | None = None,
               kind: str | None = None, strict: bool = False):
        """Returns (bool mask, info dict), or (None, info) when strict and sampling failed.

        Without strict (training) the best mask is, as a last resort, trimmed to the healthy area.
        """
        H, W = mold.shape
        unhealthy = dilate(mold, self.mold_dilate)
        free = 1.0 - unhealthy.mean()
        want_bin = want_bin or str(rng.choice(SIZE_BINS, p=self.bin_p))
        lo, hi = BIN_RANGES[want_bin]
        best = None
        for t in range(self.tries):
            k = kind or str(rng.choice(self.kinds, p=self.kind_p))
            target = rng.uniform(lo, hi)
            if target > 0.8 * free:  # not enough healthy wall in this photo for such a mask
                target = 0.8 * free
            m = self._shape(rng, k, H, W, target)
            if m is None or not m.any():
                continue
            frac = m.mean()
            overlap = (m & unhealthy).sum() / m.sum()
            ok_bin = size_bin(frac, self.bins) == want_bin
            if overlap <= self.max_overlap and ok_bin:
                return m, {"kind": k, "frac": float(frac), "bin": want_bin, "tries": t + 1}
            if best is None or overlap < best[1]:
                best = (m, overlap, k)
        if strict or best is None:
            return None, {"kind": None, "frac": 0.0, "bin": want_bin, "tries": self.tries}
        m = best[0] & ~unhealthy
        return m, {"kind": best[2], "frac": float(m.mean()), "bin": size_bin(m.mean(), self.bins),
                   "tries": self.tries, "trimmed": True}
