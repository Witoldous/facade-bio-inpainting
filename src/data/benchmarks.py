"""Fixed evaluation sets ("benchmarks"), shared by all models.

  synthetic_<split> - photos of the split + masks on HEALTHY areas; the original
                      under the mask is known, so LPIPS/PSNR/SSIM can be computed.
                      Up to one mask per size bin per photo.
  real_<split>      - photos with real mold, mask = GT mold dilated by a few px;
                      no "clean" version exists, so FID, boundary metrics,
                      the segmenter and visual assessment are used.

On-disk layout:
  <benchmarks_dir>/<name>/manifest.csv   id, stem, mask, frac, bin, kind
  <benchmarks_dir>/<name>/masks/<id>.png
Images are not copied: id -> stem -> <processed_dir>/images/<stem>.png.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.io import read_image, read_mask, write_mask
from src.data.masks import SIZE_BINS, MaskGenerator, dilate, size_bin

MANIFEST_COLS = ["id", "stem", "mask", "frac", "bin", "kind"]


def build_synthetic(processed_dir: Path, out_dir: Path, stems, bank, seed=7, masks_per_image=3,
                    mold_dilate=8, max_overlap=0.0, bins=(0.05, 0.20)) -> pd.DataFrame:
    gen = MaskGenerator(bank=bank, mold_dilate=mold_dilate, max_overlap=max_overlap, bins=bins, tries=150)
    rows = []
    for i, s in enumerate(stems):
        mold = read_mask(processed_dir / "masks" / f"{s}.png")
        rng = np.random.default_rng([seed, i])
        wanted = list(SIZE_BINS)[:masks_per_image] if masks_per_image <= 3 else list(SIZE_BINS)
        for b in wanted:
            m, info = gen.sample(rng, mold, want_bin=b, strict=True)
            if m is None:
                continue
            mid = f"{s}__{b}"
            write_mask(out_dir / "masks" / f"{mid}.png", m)
            rows.append({"id": mid, "stem": s, "mask": f"masks/{mid}.png", "frac": round(info["frac"], 5),
                         "bin": b, "kind": info["kind"]})
    df = pd.DataFrame(rows, columns=MANIFEST_COLS)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "manifest.csv", index=False)
    return df


def build_real(processed_dir: Path, out_dir: Path, stems, dilate_px=6, min_frac=0.001,
               bins=(0.05, 0.20)) -> pd.DataFrame:
    rows = []
    for s in stems:
        mold = read_mask(processed_dir / "masks" / f"{s}.png")
        if mold.mean() < min_frac:
            continue
        m = dilate(mold, dilate_px)
        write_mask(out_dir / "masks" / f"{s}.png", m)
        rows.append({"id": s, "stem": s, "mask": f"masks/{s}.png", "frac": round(float(m.mean()), 5),
                     "bin": size_bin(m.mean(), bins), "kind": "gt_mold"})
    df = pd.DataFrame(rows, columns=MANIFEST_COLS)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "manifest.csv", index=False)
    return df


@dataclass
class Sample:
    id: str
    stem: str
    image: np.ndarray   # HxWx3 uint8 - input (for synthetic also the original/target)
    mask: np.ndarray    # HxW bool
    frac: float
    bin: str


class Benchmark:
    """Benchmark reader: for s in Benchmark(cfg, 'synthetic_test'): ..."""

    def __init__(self, cfg: dict, name: str):
        self.name = name
        self.dir = Path(cfg["benchmarks_dir"]) / name
        self.images_dir = Path(cfg["processed_dir"]) / "images"
        if not (self.dir / "manifest.csv").exists():
            raise FileNotFoundError(f"Missing {self.dir / 'manifest.csv'}. Run scripts/make_benchmarks.py")
        self.df = pd.read_csv(self.dir / "manifest.csv")
        self.has_target = name.startswith("synthetic")

    def __len__(self):
        return len(self.df)

    def __iter__(self):
        for r in self.df.itertuples():
            yield self.get(r)

    def get(self, r) -> Sample:
        return Sample(r.id, r.stem, read_image(self.images_dir / f"{r.stem}.png"),
                      read_mask(self.dir / r.mask), float(r.frac), r.bin)

    def get_by_id(self, sample_id: str) -> Sample:
        return self.get(next(self.df[self.df["id"] == sample_id].itertuples()))

    def subset(self, n: int | None, seed=0) -> "Benchmark":
        """A random but fixed subset (e.g. for a quick prompt test)."""
        if n and n < len(self.df):
            self.df = self.df.sample(n=n, random_state=seed).sort_values("id").reset_index(drop=True)
        return self
