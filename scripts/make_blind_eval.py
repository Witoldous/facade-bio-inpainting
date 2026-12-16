#!/usr/bin/env python3
"""Visual assessment (d): anonymised sheets for ranking results without knowing which model did what.

For every sample it saves an image: the input with the mask + model results in
random order, labelled A, B, C... The key (letter -> model) goes to key.csv,
and answers.csv is left to be filled in (ranking of letters, best first).

  python scripts/make_blind_eval.py --runs telea lama sd_lora gan --bench real_test --n_per_bin 5
  python scripts/make_blind_eval.py --score results/blind/real_test   # after filling in answers.csv
"""
import _bootstrap  # noqa: F401

import argparse
import string
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.benchmarks import Benchmark
from src.data.io import read_image
from src.eval.compose import compose
from src.eval.grids import overlay, pick_samples, save_grid


def make(cfg, runs, bname, n_per_bin, seed):
    bench = Benchmark(cfg, bname)
    out = cfg["results_dir"] / "blind" / bname
    ids = pick_samples(bench.df, n_per_bin, seed)
    rng = np.random.default_rng(seed)
    key, ans = [], []
    for k, i in enumerate(ids):
        s = bench.get_by_id(i)
        order = rng.permutation(runs)
        letters = list(string.ascii_uppercase[:len(runs)])
        cells = {"input + mask": overlay(s.image, s.mask)}
        for L, run in zip(letters, order):
            cells[L] = compose(s.image, read_image(cfg["results_dir"] / run / bname / "raw" / f"{i}.png"), s.mask)
            key.append({"sheet": k + 1, "id": i, "letter": L, "model": run})
        save_grid([{"id": f"sheet {k + 1}", "cells": cells}], ["input + mask"] + letters,
                  out / f"sheet_{k + 1:03d}.png", thumb_w=640)
        ans.append({"sheet": k + 1, "ranking": "", "comment": ""})
    pd.DataFrame(key).to_csv(out / "key.csv", index=False)
    pd.DataFrame(ans).to_csv(out / "answers.csv", index=False)
    print(f"{len(ids)} sheets in {out}. Fill in answers.csv with a ranking of letters, e.g. 'B,A,C' (best first).")


def score(d: Path):
    key = pd.read_csv(d / "key.csv")
    ans = pd.read_csv(d / "answers.csv").dropna(subset=["ranking"])
    rows = []
    for a in ans.itertuples():
        for pos, L in enumerate(str(a.ranking).replace(" ", "").split(","), start=1):
            m = key[(key.sheet == a.sheet) & (key.letter == L)]
            if len(m):
                rows.append({"sheet": a.sheet, "model": m.model.iloc[0], "rank": pos})
    df = pd.DataFrame(rows)
    res = df.groupby("model")["rank"].agg(["mean", "median", "count"])
    res["first_place"] = df[df["rank"] == 1].groupby("model").size().reindex(res.index).fillna(0).astype(int)
    res = res.sort_values("mean")
    res.to_csv(d / "ranking.csv")
    print(res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--bench", default="real_test")
    ap.add_argument("--n_per_bin", type=int, default=5)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--score", default=None)
    a = ap.parse_args()
    if a.score:
        return score(Path(a.score))
    make(load_config(a.config), a.runs, a.bench, a.n_per_bin, a.seed)


if __name__ == "__main__":
    main()
