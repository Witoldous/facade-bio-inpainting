"""Running a model on a benchmark: saves raw outputs + per-image time and GPU memory.

Results layout (read by scripts/evaluate.py):
  results/<run>/<benchmark>/raw/<id>.png   raw model output (before compositing)
  results/<run>/<benchmark>/timing.csv     id, seconds, peak_gpu_mb
  results/<run>/<benchmark>/run.json       model, parameters, hardware, date
<run> is the variant name, e.g. telea, lama, lama_ft, sd_prompt_short, sd_lora, gan.
A model with its own inference script only has to write files in this layout.
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.benchmarks import Benchmark
from src.data.io import write_image
from src.models.base import Inpainter


def hardware() -> dict:
    hw = {"python": platform.python_version(), "torch": torch.__version__, "cpu": platform.processor()}
    if torch.cuda.is_available():
        hw["gpu"] = torch.cuda.get_device_name(0)
        hw["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2)
    return hw


class Timer:
    """Wall-clock time with CUDA synchronisation and peak PyTorch allocator memory."""

    def __enter__(self):
        self.cuda = torch.cuda.is_available()
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.cuda:
            torch.cuda.synchronize()
            self.peak_mb = torch.cuda.max_memory_allocated() / 2 ** 20
        else:
            self.peak_mb = float("nan")
        self.seconds = time.perf_counter() - self.t0


def run_benchmark(model: Inpainter, bench: Benchmark, out_dir: Path, run_name: str,
                  extra: dict | None = None, warmup: int = 1, overwrite=False, progress=True) -> Path:
    d = out_dir / run_name / bench.name
    (d / "raw").mkdir(parents=True, exist_ok=True)
    model.setup()
    samples = list(bench.df.itertuples())
    # warm-up (kernel compilation, caches) - not included in timing
    for r in samples[:warmup]:
        s = bench.get(r)
        model.inpaint(s.image, s.mask)
    timing = []
    it = samples
    if progress:
        from tqdm import tqdm
        it = tqdm(samples, desc=f"{run_name}/{bench.name}")
    for r in it:
        p = d / "raw" / f"{r.id}.png"
        if p.exists() and not overwrite:
            continue
        s = bench.get(r)
        with Timer() as t:
            raw = model.inpaint(s.image, s.mask)
        if raw.shape != s.image.shape or raw.dtype != np.uint8:
            raise ValueError(f"{run_name}: output {raw.shape} {raw.dtype}, expected {s.image.shape} uint8")
        write_image(p, raw)
        timing.append({"id": r.id, "seconds": t.seconds, "peak_gpu_mb": t.peak_mb})
    tp = d / "timing.csv"
    new = pd.DataFrame(timing, columns=["id", "seconds", "peak_gpu_mb"])
    if tp.exists() and not overwrite:
        new = pd.concat([pd.read_csv(tp), new]).drop_duplicates("id", keep="last")
    new.to_csv(tp, index=False)
    info = {"run": run_name, "benchmark": bench.name, "model": model.describe(), "extra": extra or {},
            "n": len(samples), "hardware": hardware(), "date": datetime.now().isoformat(timespec="seconds")}
    (d / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return d
