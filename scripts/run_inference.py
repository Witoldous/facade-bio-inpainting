#!/usr/bin/env python3
"""Runs a model on a benchmark and saves raw outputs, time and GPU memory.

  python scripts/run_inference.py --model telea --bench synthetic_test real_test
  python scripts/run_inference.py --model telea --run telea_r9 --kw radius=9 --bench synthetic_val
  python scripts/run_inference.py --model telea --bench synthetic_test --limit 20   # quick test
"""
import _bootstrap  # noqa: F401

import argparse
import ast

from src.config import load_config
from src.data.benchmarks import Benchmark
from src.eval.inference import run_benchmark
from src.models.base import get_model


def parse_kw(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", default=None, help="variant name (default = model)")
    ap.add_argument("--kw", nargs="*", help="model parameters, e.g. radius=9")
    ap.add_argument("--bench", nargs="+", default=["synthetic_test", "real_test"])
    ap.add_argument("--limit", type=int, default=None, help="only N random samples (fixed selection)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    kw = parse_kw(args.kw)
    model = get_model(args.model, **kw)
    for b in args.bench:
        bench = Benchmark(cfg, b).subset(args.limit)
        d = run_benchmark(model, bench, cfg["results_dir"], args.run or args.model, extra={"kwargs": kw},
                          overwrite=args.overwrite)
        print(f"saved {d}")


if __name__ == "__main__":
    main()
