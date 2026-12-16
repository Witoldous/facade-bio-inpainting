#!/usr/bin/env python3
"""Step 1: resizes whole photos and GT masks to 768x576 (portrait 576x768), no crops.

Output:
  data/processed/images/<stem>.png, data/processed/masks/<stem>.png (0/255)
  data/processed/manifest.csv  - sizes, aspect ratio, mold fraction, what was done
  data/processed/stats.json + stats.png - dataset statistics for the data chapter

Examples:
  python scripts/prepare_data.py                       # paths from configs/data.yaml
  python scripts/prepare_data.py --raw_dir /other/path --workers 8
  python scripts/prepare_data.py --dry_run             # report on aspect ratios and masks only
"""
import _bootstrap  # noqa: F401

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import load_config
from src.data.io import detect_dirs, find_pairs, read_image, read_raw_mask, write_image, write_mask
from src.data.masks import size_bin
from src.data.resize import resize_pair


def probe(pair):
    """Quick read of image size and mask values without decoding the whole photo."""
    ip, mp = pair
    with Image.open(ip) as im:
        w, h = im.size
        exif_rot = im.getexif().get(0x0112, 1) in (5, 6, 7, 8)
    if exif_rot:
        w, h = h, w
    vals = None
    if mp is not None:
        with Image.open(mp) as m:
            a = np.asarray(m)
            u = np.unique(a)
            vals = f"{m.mode}:{','.join(map(str, u[:6]))}{'...' if len(u) > 6 else ''}"
    return w, h, vals


def process(args):
    ip, mp, out_dir, size, mode, tol, overwrite = args
    stem = ip.stem
    oi, om = out_dir / "images" / f"{stem}.png", out_dir / "masks" / f"{stem}.png"
    img = read_image(ip)
    h, w = img.shape[:2]
    mold = read_raw_mask(mp) if mp is not None else np.zeros((h, w), bool)
    if mold.shape != (h, w):
        mold = np.asarray(Image.fromarray(mold).resize((w, h), Image.NEAREST))
    src_frac = float(mold.mean())
    if overwrite or not (oi.exists() and om.exists()):
        img_r, m_r, note = resize_pair(img, mold, size, mode, tol)
        write_image(oi, img_r)
        write_mask(om, m_r)
    else:
        img_r, note = np.asarray(Image.open(oi)), "existing"
        m_r = np.asarray(Image.open(om)) > 127
    return {"stem": stem, "src_image": str(ip), "src_mask": str(mp) if mp else "",
            "orig_w": w, "orig_h": h, "out_w": img_r.shape[1], "out_h": img_r.shape[0],
            "orientation": "landscape" if w >= h else "portrait",
            "aspect": round(w / h, 4), "aspect_note": note,
            "mold_frac_src": round(src_frac, 5), "mold_frac": round(float(m_r.mean()), 5)}


def save_stats(df: pd.DataFrame, out_dir: Path, bins):
    fr = df["mold_frac"]
    st = {
        "n_images": int(len(df)),
        "n_without_mask_file": int((df["src_mask"] == "").sum()),
        "n_without_mold": int((fr == 0).sum()),
        "orientation": df["orientation"].value_counts().to_dict(),
        "aspect_counts": {str(k): int(v) for k, v in df["aspect"].value_counts().head(10).items()},
        "aspect_fixed": int((df["aspect_note"].fillna("").str.len() > 0).sum()),
        "original_sizes_top": {f"{w}x{h}": int(n) for (w, h), n in
                               Counter(zip(df.orig_w, df.orig_h)).most_common(10)},
        "mold_frac": {"mean": float(fr.mean()), "median": float(fr.median()),
                      "p90": float(fr.quantile(0.9)), "max": float(fr.max())},
        "mold_bins": Counter(size_bin(f, bins) if f > 0 else "none" for f in fr),
    }
    (out_dir / "stats.json").write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].hist(fr[fr > 0] * 100, bins=50, color="#4a7")
    for b in bins:
        ax[0].axvline(b * 100, color="k", ls="--", lw=0.8)
    ax[0].set_xlabel("mold fraction of the image [%]"); ax[0].set_ylabel("number of photos")
    ax[0].set_title("Mold size distribution (photos with mold)")
    ax[1].hist(df["aspect"], bins=40, color="#47a"); ax[1].axvline(4 / 3, color="k", ls="--", lw=0.8)
    ax[1].set_xlabel("aspect ratio w/h"); ax[1].set_title("Aspect ratio of the originals")
    fig.tight_layout(); fig.savefig(out_dir / "stats.png", dpi=110)
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--raw_dir", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="report only, write nothing")
    args = ap.parse_args()
    cfg = load_config(args.config)
    raw = Path(args.raw_dir or cfg["raw_dir"])
    out_dir = Path(args.out_dir) if args.out_dir else cfg["processed_dir"]
    size, bins = tuple(cfg["size"]), tuple(cfg["mask_bins"])

    img_dir, mask_dir = detect_dirs(raw, cfg.get("images_subdir"), cfg.get("masks_subdir"))
    pairs, missing = find_pairs(img_dir, mask_dir)
    print(f"Images: {img_dir} ({len(pairs)})\nMasks:  {mask_dir} ({missing} images without a mask)")
    dup = [s for s, n in Counter(p.stem for p, _ in pairs).items() if n > 1]
    if dup:
        raise SystemExit(f"Duplicate file names (different extensions): {dup[:5]}")

    with ProcessPoolExecutor(args.workers) as ex:
        probes = list(ex.map(probe, pairs, chunksize=16))
    asp = Counter(round(w / h, 3) for w, h, _ in probes)
    vals = Counter(v for *_, v in probes if v)
    print("Aspect ratios (w/h):", dict(asp.most_common(6)))
    print("Mask values (mode:values):", dict(vals.most_common(5)))
    off = sum(abs(max(w, h) / min(w, h) / (4 / 3) - 1) > cfg["aspect_tolerance"] for w, h, _ in probes)
    print(f"Photos that are not 4:3: {off} (aspect_mode={cfg['aspect_mode']})")
    if args.dry_run:
        return

    jobs = [(ip, mp, out_dir, size, cfg["aspect_mode"], cfg["aspect_tolerance"], args.overwrite)
            for ip, mp in pairs]
    from tqdm import tqdm
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(tqdm(ex.map(process, jobs, chunksize=8), total=len(jobs), desc="resizing"))
    df = pd.DataFrame(rows).sort_values("stem")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "manifest.csv", index=False)
    st = save_stats(df, out_dir, bins)
    print(json.dumps(st, indent=2, ensure_ascii=False, default=int))
    print(f"Saved {len(df)} pairs to {out_dir}")


if __name__ == "__main__":
    main()
