#!/usr/bin/env python3
"""A synthetic "facade" dataset for testing the whole pipeline without real photos.

  python scripts/make_toy_dataset.py --out /tmp/toy_raw --n 60
Creates <out>/images/*.jpg and <out>/masks/*.png (0/1 masks, mold = 1, to exercise
the mask reader). Some photos are portrait and some are not 4:3, to test those paths.
"""
import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def facade(rng, w, h):
    base = rng.uniform(140, 225, 3)
    img = np.ones((h, w, 3), np.float32) * base
    if rng.random() < 0.6:  # bricks
        bh, bw = int(rng.integers(28, 50)), int(rng.integers(80, 130))
        for r, y in enumerate(range(0, h, bh)):
            img[y:y + 4] *= 0.75
            off = (r % 2) * bw // 2
            for x in range(-off, w, bw):
                if x >= 0:
                    img[y:y + bh, x:x + 4] *= 0.75
                img[y + 4:y + bh, max(x + 4, 0):max(x + bw, 0)] *= rng.uniform(0.9, 1.1)
    img += rng.normal(0, 7, img.shape)
    mold = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(0, 4))):
        c = (int(rng.integers(0, w)), int(rng.integers(h // 3, h)))
        cv2.ellipse(mold, c, (int(rng.integers(20, w // 6)), int(rng.integers(15, h // 6))),
                    float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
    mold = cv2.GaussianBlur(mold, (0, 0), 6) > 0.5
    img[mold] = img[mold] * 0.45 + np.array([40, 60, 30]) * 0.55
    return np.clip(img, 0, 255).astype(np.uint8), mold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for i in range(a.n):
        w, h = (1600, 1200)
        if i % 10 == 3:
            w, h = h, w          # portrait
        if i % 15 == 7:
            w, h = 1600, 1000    # not 4:3
        img, mold = facade(rng, w, h)
        Image.fromarray(img).save(out / "images" / f"bud{i // 4:02d}_{i:04d}.jpg", quality=92)
        Image.fromarray(mold.astype(np.uint8)).save(out / "masks" / f"bud{i // 4:02d}_{i:04d}.png")  # 0/1
    print(f"saved {a.n} pairs to {out}")


if __name__ == "__main__":
    main()
