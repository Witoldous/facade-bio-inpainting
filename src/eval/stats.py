"""Summaries and statistical tests on per-image results."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# direction of "better": True = higher is better, False = lower is better
HIGHER_IS_BETTER = {"psnr_mask": True, "ssim_mask": True, "out_psnr": True,
                    "lpips_mask": False, "lpips_band": False, "lpips_full": False,
                    "bpd": False, "bpd_excess": False, "out_mae": False, "out_changed_frac": False,
                    "seg_residual_frac": False, "seg_detected": False, "seconds": False, "peak_gpu_mb": False}


def bootstrap_ci(x: np.ndarray, n=2000, alpha=0.05, seed=0):
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summarize(df: pd.DataFrame, metrics: list[str], by=("model", "bin")) -> pd.DataFrame:
    """Mean, median, std and 95% CI (bootstrap) for every metric, per model x size bin.

    Adds rows with bin='all' (all masks pooled).
    """
    rows = []
    allbins = df.assign(bin="all")
    for keys, g in pd.concat([df, allbins]).groupby(list(by), sort=False):
        r = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        r["n"] = len(g)
        for m in metrics:
            if m not in g:
                continue
            x = g[m].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            r[f"{m}_mean"] = float(x.mean()) if len(x) else np.nan
            r[f"{m}_median"] = float(np.median(x)) if len(x) else np.nan
            r[f"{m}_std"] = float(x.std(ddof=1)) if len(x) > 1 else np.nan
            lo, hi = bootstrap_ci(x)
            r[f"{m}_ci_lo"], r[f"{m}_ci_hi"] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m, running = len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def pairwise_wilcoxon(df: pd.DataFrame, metric: str, models: list[str] | None = None,
                      by_bin: bool = True) -> pd.DataFrame:
    """Wilcoxon signed-rank test on paired samples, every pair of models, Holm correction.

    Holm is applied separately within each group (size bin) for the given metric.
    effect_rb - rank-biserial correlation: >0 means model_a has larger values.
    """
    models = models or sorted(df["model"].unique())
    groups = [("all", df)] + (list(df.groupby("bin")) if by_bin else [])
    out = []
    for b, g in groups:
        piv = g.pivot_table(index="id", columns="model", values=metric)
        rows = []
        for a, c in itertools.combinations(models, 2):
            if a not in piv or c not in piv:
                continue
            pair = piv[[a, c]].replace([np.inf, -np.inf], np.nan).dropna()
            d = (pair[a] - pair[c]).to_numpy()
            if len(d) < 5 or np.allclose(d, 0):
                p, stat = np.nan, np.nan
            else:
                res = wilcoxon(pair[a], pair[c], zero_method="wilcox")
                p, stat = float(res.pvalue), float(res.statistic)
            nz = d[d != 0]
            if len(nz):
                ranks = pd.Series(np.abs(nz)).rank().to_numpy()
                rb = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()
            else:
                rb = 0.0
            better = HIGHER_IS_BETTER.get(metric)
            winner = "" if better is None or not len(d) else (
                a if (np.median(d) > 0) == better and np.median(d) != 0 else (c if np.median(d) != 0 else ""))
            rows.append({"metric": metric, "bin": b, "model_a": a, "model_b": c, "n": len(d),
                         "median_a": float(pair[a].median()) if len(d) else np.nan,
                         "median_b": float(pair[c].median()) if len(d) else np.nan,
                         "median_diff": float(np.median(d)) if len(d) else np.nan,
                         "W": stat, "p": p, "effect_rb": float(rb), "better_median": winner})
        if rows:
            ps = np.array([r["p"] for r in rows], float)
            ok = np.isfinite(ps)
            adj = np.full_like(ps, np.nan)
            adj[ok] = holm(ps[ok])
            for r, pa in zip(rows, adj):
                r["p_holm"] = pa
                r["significant_0.05"] = bool(pa < 0.05) if np.isfinite(pa) else False
        out += rows
    return pd.DataFrame(out)
