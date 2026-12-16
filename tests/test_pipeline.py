"""Fast unit tests of the pipeline (no real data needed): pytest -q"""
import numpy as np
import pytest

from src.data.masks import MaskGenerator, blob_mask, brush_mask, dilate, size_bin
from src.data.resize import resize_pair
from src.data.splits import make_splits
from src.eval.compose import compose
from src.eval.metrics import boundary_pixel_difference, outside_change, psnr_masked, ssim_masked
from src.eval.stats import holm, pairwise_wilcoxon


def rand_img(h=576, w=768, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_resize_landscape_portrait_and_crop():
    img, m = rand_img(1200, 1600), np.zeros((1200, 1600), bool)
    m[:600] = True
    r, rm, note = resize_pair(img, m)
    assert r.shape == (576, 768, 3) and rm.shape == (576, 768) and note == ""
    assert abs(rm.mean() - 0.5) < 0.01
    r, rm, _ = resize_pair(rand_img(1600, 1200), np.zeros((1600, 1200), bool))
    assert r.shape == (768, 576, 3)
    r, rm, note = resize_pair(rand_img(1000, 1600), np.zeros((1000, 1600), bool))
    assert r.shape == (576, 768, 3) and note.startswith("crop")


def test_size_bins():
    assert size_bin(0.01) == "small" and size_bin(0.05) == "medium" and size_bin(0.2) == "large"


@pytest.mark.parametrize("want", ["small", "medium", "large"])
def test_mask_generator_avoids_mold(want):
    mold = np.zeros((576, 768), bool)
    mold[400:, :300] = True
    gen = MaskGenerator(mold_dilate=8)
    rng = np.random.default_rng(1)
    for _ in range(5):
        m, info = gen.sample(rng, mold, want_bin=want, strict=True)
        assert m is not None, info
        assert size_bin(m.mean()) == want
        assert not (m & dilate(mold, 8)).any()


def test_shapes_nonempty():
    rng = np.random.default_rng(0)
    assert brush_mask(rng, 576, 768, 0.1).mean() > 0.02
    assert blob_mask(rng, 576, 768, 0.1).mean() > 0.02


def test_metrics_identity_and_outside():
    img = rand_img()
    m = np.zeros((576, 768), bool); m[100:200, 100:300] = True
    assert psnr_masked(img, img, m) == float("inf")
    assert ssim_masked(img, img, m) == pytest.approx(1.0)
    raw = img.copy(); raw[300:] = 0          # the model changed something outside the mask
    oc = outside_change(img, raw, m)
    assert oc["out_mae"] > 0 and oc["out_changed_frac"] > 0.3
    out = compose(img, raw, m)
    assert (out[~m] == img[~m]).all()


def test_bpd_detects_seam():
    img = np.full((100, 100, 3), 120, np.uint8)
    m = np.zeros((100, 100), bool); m[30:70, 30:70] = True
    assert boundary_pixel_difference(img, m) == 0
    bad = img.copy(); bad[m] = 160
    assert boundary_pixel_difference(bad, m) == pytest.approx(40)


def test_splits_disjoint_and_grouped():
    rows = [{"stem": f"b{i // 5}_{i}", "mold_frac": (i % 7) / 30} for i in range(200)]
    s = make_splits(rows, group_regex=r"^(b\d+)_")
    all_ = s["train"] + s["val"] + s["test"]
    assert len(all_) == len(set(all_)) == 200
    g = {k: {x.split("_")[0] for x in v} for k, v in s.items()}
    assert not (g["train"] & g["test"]) and not (g["train"] & g["val"])
    assert make_splits(rows, group_regex=r"^(b\d+)_") == s  # deterministyczny


def test_holm_and_wilcoxon():
    assert list(holm([0.01, 0.04, 0.03])) == pytest.approx([0.03, 0.06, 0.06])
    import pandas as pd
    rng = np.random.default_rng(0)
    ids = [f"i{k}" for k in range(40)]
    a = rng.normal(0.5, 0.05, 40)
    df = pd.DataFrame({"id": ids * 2, "bin": ["all"] * 80, "model": ["a"] * 40 + ["b"] * 40,
                       "lpips_mask": np.r_[a, a + 0.05]})
    r = pairwise_wilcoxon(df, "lpips_mask", ["a", "b"], by_bin=False)
    assert r.iloc[0]["p"] < 1e-4 and r.iloc[0]["better_median"] == "a"
