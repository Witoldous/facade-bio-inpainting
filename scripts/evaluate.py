#!/usr/bin/env python3
"""Evaluation: one script for all models.

Input:  results/<run>/<benchmark>/raw/*.png (+ timing.csv) from run_inference.py
Output:
  results/<run>/<benchmark>/metrics.csv          per-image metrics
  results/<run>/<benchmark>/dataset_metrics.json FID, KID
  results/summary/<benchmark>/summary.csv        mean/median/CI, model x size bin
  results/summary/<benchmark>/main_table.csv|.md main table for the thesis
  results/summary/<benchmark>/wilcoxon.csv       pairwise model tests (Holm)
  results/summary/<benchmark>/grid.png           comparison grid

  python scripts/evaluate.py --runs telea --bench synthetic_test real_test
  python scripts/evaluate.py --runs telea lama sd_lora --bench synthetic_test --segmenter src.segmentation.unet:Seg
"""
import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import load_config
from src.data.benchmarks import Benchmark
from src.data.io import read_image
from src.data.splits import load_split
from src.eval.compose import compose
from src.eval.grids import overlay, pick_samples, save_grid
from src.eval.metrics import LPIPSMetric, per_image_metrics
from src.eval.stats import pairwise_wilcoxon, summarize
from src.segmentation.interface import load_segmenter, segmentation_metrics

KEY_SYN = ["lpips_mask", "psnr_mask", "ssim_mask", "lpips_band", "bpd", "bpd_excess",
           "out_mae", "out_changed_frac", "seg_residual_frac", "seg_detected", "seconds", "peak_gpu_mb"]
KEY_REAL = ["bpd", "out_mae", "out_changed_frac", "seg_residual_frac", "seg_detected", "seconds", "peak_gpu_mb"]


def eval_run(cfg, run, bench, lp, seg, force=False):
    d = cfg["results_dir"] / run / bench.name
    mp = d / "metrics.csv"
    if mp.exists() and not force:
        return pd.read_csv(mp)
    if not (d / "raw").is_dir():
        raise FileNotFoundError(f"Missing {d / 'raw'}: run scripts/run_inference.py --run {run} first")
    e = cfg["eval"]
    rows = []
    for r in tqdm(list(bench.df.itertuples()), desc=f"miary {run}/{bench.name}"):
        rp = d / "raw" / f"{r.id}.png"
        if not rp.exists():
            continue
        s = bench.get(r)
        raw = read_image(rp)
        m = per_image_metrics(s.image, raw, s.mask, lp, bench.has_target, e["lpips_dilate_px"], e["band_px"],
                              e["change_thr"])
        if seg is not None:
            m.update(segmentation_metrics(seg, compose(s.image, raw, s.mask), s.mask, s.image))
        rows.append({"id": r.id, "stem": r.stem, "bin": r.bin, "frac": r.frac, **m})
    df = pd.DataFrame(rows)
    missing = len(bench.df) - len(df)
    if missing:
        print(f"WARNING {run}/{bench.name}: {missing} outputs missing - pairwise tests will use the common subset")
    if (d / "timing.csv").exists():
        df = df.merge(pd.read_csv(d / "timing.csv"), on="id", how="left")
    df.to_csv(mp, index=False)
    return df


def dataset_metrics(cfg, run, bench, inc, ref_feats, force=False):
    from src.eval.fid import fid_from_feats, kid_from_feats
    d = cfg["results_dir"] / run / bench.name
    p = d / "dataset_metrics.json"
    if p.exists() and not force:
        return json.loads(p.read_text())

    def outs():
        for r in bench.df.itertuples():
            rp = d / "raw" / f"{r.id}.png"
            if rp.exists():
                s = bench.get(r)
                yield compose(s.image, read_image(rp), s.mask)
    f = inc(outs())
    kid, kid_std = kid_from_feats(f, ref_feats)
    res = {"fid": fid_from_feats(f, ref_feats), "kid": kid, "kid_std": kid_std,
           "n": int(len(f)), "n_ref": int(len(ref_feats))}
    p.write_text(json.dumps(res, indent=2))
    return res


def reference_features(cfg, bench, inc):
    from src.eval.fid import cached_features
    proc = cfg["processed_dir"]
    if bench.has_target:  # originals of the same samples
        ids = bench.df["stem"].tolist()
        tag = f"syn:{bench.name}"
    else:
        ids = load_split("train", cfg["splits_dir"])
        if cfg["eval"]["fid_real_reference"] == "healthy_train":
            man = pd.read_csv(proc / "manifest.csv").set_index("stem")
            healthy = [s for s in ids if man.loc[s, "mold_frac"] < cfg["eval"]["fid_healthy_max_frac"]]
            if len(healthy) >= 50:
                ids = healthy
            else:
                print(f"WARNING: only {len(healthy)} healthy photos in train, FID reference = the whole train split")
        tag = "real_ref"
    return cached_features(inc, [tag] + ids, lambda: (read_image(proc / "images" / f"{s}.png") for s in ids),
                           cfg["results_dir"] / "_cache")


def main_table(summ: pd.DataFrame, dsm: dict, metrics: list[str]) -> pd.DataFrame:
    t = summ[summ["bin"] == "all"].set_index("model")
    cols = {}
    for m in metrics:
        if f"{m}_mean" in t and t[f"{m}_mean"].notna().any():
            cols[m] = t[f"{m}_mean"]
    out = pd.DataFrame(cols)
    for k in ("fid", "kid"):
        if any(k in v for v in dsm.values()):
            out[k] = pd.Series({m: v.get(k, np.nan) for m, v in dsm.items()})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--bench", nargs="+", default=["synthetic_test", "real_test"])
    ap.add_argument("--segmenter", default=None, help="segmenter module:Class (stage 6)")
    ap.add_argument("--no_fid", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute instead of using cached results")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    lp = LPIPSMetric(args.device)
    seg = load_segmenter(args.segmenter)
    inc = None
    if not args.no_fid:
        from src.eval.fid import InceptionFeatures
        inc = InceptionFeatures(args.device)

    for bname in args.bench:
        bench = Benchmark(cfg, bname)
        out = cfg["results_dir"] / "summary" / bname
        out.mkdir(parents=True, exist_ok=True)
        frames, dsm = [], {}
        ref = reference_features(cfg, bench, inc) if inc is not None else None
        for run in args.runs:
            df = eval_run(cfg, run, bench, lp, seg, args.force)
            frames.append(df.assign(model=run))
            if inc is not None:
                dsm[run] = dataset_metrics(cfg, run, bench, inc, ref, args.force)
        all_df = pd.concat(frames, ignore_index=True)
        keys = KEY_SYN if bench.has_target else KEY_REAL
        keys = [k for k in keys if k in all_df]
        summ = summarize(all_df, keys)
        summ.to_csv(out / "summary.csv", index=False)
        mt = main_table(summ, dsm, keys)
        mt.to_csv(out / "main_table.csv")
        (out / "main_table.md").write_text(mt.to_markdown(floatfmt=".4f") if _has_tabulate() else mt.to_string())
        (out / "dataset_metrics.json").write_text(json.dumps(dsm, indent=2))
        if len(args.runs) > 1:
            tests = [k for k in ("lpips_mask", "psnr_mask", "ssim_mask", "lpips_band", "bpd", "bpd_excess",
                                 "out_mae", "seg_residual_frac") if k in all_df]
            pd.concat([pairwise_wilcoxon(all_df, k, args.runs) for k in tests]).to_csv(out / "wilcoxon.csv",
                                                                                       index=False)
        # comparison grid
        ids = pick_samples(bench.df, cfg["eval"]["grid_per_bin"])
        cols = ["input + mask"] + (["original"] if bench.has_target else []) + args.runs
        rows, scores = [], {}
        for i in ids:
            s = bench.get_by_id(i)
            label = f"{i} ({s.bin}, {s.frac:.0%})"
            cells = {"input + mask": overlay(s.image, s.mask)}
            if bench.has_target:
                cells["original"] = s.image
            for run in args.runs:
                rp = cfg["results_dir"] / run / bname / "raw" / f"{i}.png"
                if not rp.exists():
                    continue
                cells[run] = compose(s.image, read_image(rp), s.mask)
                m = all_df[(all_df.model == run) & (all_df.id == i)]
                if len(m) and "lpips_mask" in m:
                    scores[(label, run)] = f"LPIPS {m.lpips_mask.iloc[0]:.3f}  PSNR {m.psnr_mask.iloc[0]:.1f}"
                elif len(m):
                    scores[(label, run)] = f"BPD {m.bpd.iloc[0]:.1f}"
            rows.append({"id": label, "cells": cells})
        save_grid(rows, cols, out / "grid.png", title=bname, scores=scores)
        print(f"\n== {bname} ==")
        print(mt.to_string(float_format=lambda x: f"{x:.4f}"))
        print(f"saved {out}")


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
