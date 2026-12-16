#!/usr/bin/env python3
"""Step 2: fixed train/val/test split saved in splits/ (these files are committed).

The split is stratified by mold fraction (none / small / medium / large) so every
subset has a similar distribution. If the building can be read from file names,
set split.group_regex in the config: all photos of one building then go to the
same subset (no leakage of the same wall between train and test).

  python scripts/make_splits.py
  python scripts/make_splits.py --group_regex "^(\\w+?)_\\d+$"
  python scripts/make_splits.py --force     # overwrite an existing split
"""
import _bootstrap  # noqa: F401

import argparse
import hashlib
from collections import Counter

import pandas as pd

from src.config import load_config
from src.data.splits import make_splits, save_splits, strata


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--group_regex", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sp = cfg["split"]
    out = cfg["splits_dir"]
    if (out / "test.txt").exists() and not args.force:
        raise SystemExit("splits/ already exists. The split is meant to be fixed; use --force only deliberately.")
    df = pd.read_csv(cfg["processed_dir"] / "manifest.csv")
    rows = df[["stem", "mold_frac"]].to_dict("records")
    regex = args.group_regex or sp.get("group_regex")
    bins = tuple(cfg["mask_bins"])
    splits = make_splits(rows, tuple(sp["fractions"]), sp["seed"], regex, bins)
    frac = dict(zip(df.stem, df.mold_frac))
    meta = {"seed": sp["seed"], "fractions": sp["fractions"], "group_regex": regex,
            "counts": {k: len(v) for k, v in splits.items()},
            "strata": {k: dict(Counter(strata(frac[s], bins) for s in v)) for k, v in splits.items()},
            "sha1": {k: hashlib.sha1("\n".join(v).encode()).hexdigest()[:12] for k, v in splits.items()}}
    save_splits(splits, out, meta)
    for k in splits:
        print(f"{k:5s} {meta['counts'][k]:5d}  {meta['strata'][k]}")
    print(f"Saved {out}. Commit splits/ to the repository (git add splits && git commit).")


if __name__ == "__main__":
    main()
