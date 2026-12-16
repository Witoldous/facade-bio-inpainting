#!/usr/bin/env python3
"""Step 3: fixed evaluation sets shared by all models.

  synthetic_val, synthetic_test - masks on healthy wall (original known)
  real_val, real_test           - real mold (dilated GT mask)

"gt" mask shapes come exclusively from the training split.
  python scripts/make_benchmarks.py
  python scripts/make_benchmarks.py --sets synthetic_test real_test
"""
import _bootstrap  # noqa: F401

import argparse
import shutil

from src.config import load_config
from src.data.benchmarks import build_real, build_synthetic
from src.data.io import read_mask
from src.data.masks import build_shape_bank
from src.data.splits import load_split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--sets", nargs="+", default=["synthetic_val", "synthetic_test", "real_val", "real_test"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    proc, bdir, bins = cfg["processed_dir"], cfg["benchmarks_dir"], tuple(cfg["mask_bins"])
    bank = None
    for name in args.sets:
        kind, split = name.split("_", 1)
        out = bdir / name
        if (out / "manifest.csv").exists():
            if not args.force:
                print(f"{name}: exists, skipping (use --force to rebuild)")
                continue
            shutil.rmtree(out)
        stems = load_split(split, cfg["splits_dir"])
        if kind == "synthetic":
            if bank is None:
                bank = build_shape_bank([read_mask(proc / "masks" / f"{s}.png") for s in load_split("train", cfg["splits_dir"])])
            sc = cfg["synthetic_test"]
            df = build_synthetic(proc, out, stems, bank, seed=sc["seed"] + (split == "val") * 1000,
                                 masks_per_image=sc["masks_per_image"], mold_dilate=sc["mold_dilate_px"],
                                 max_overlap=sc["healthy_max_overlap"], bins=bins)
        else:
            df = build_real(proc, out, stems, dilate_px=cfg["real_test"]["mask_dilate_px"], bins=bins)
        print(f"{name}: {len(df)} samples from {df.stem.nunique() if len(df) else 0} photos, "
              f"bins: {df['bin'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
