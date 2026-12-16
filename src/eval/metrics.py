"""Per-image metrics. All functions take HxWx3 uint8 images and HxW bool masks.

Naming:
  image - input (on the synthetic set also the original, i.e. the target),
  raw   - raw model output (before compositing),
  out   - composited result: mask region from `raw`, the rest from `image`.

Conventions (to be described in the thesis, "Evaluation methods" chapter):
  * LPIPS: AlexNet, version 0.1, input in [-1, 1]; the spatial map is averaged
    inside the mask dilated by `lpips_dilate` px (catches seams at the boundary),
  * PSNR, SSIM: mask pixels only (SSIM: full-image map averaged inside the mask),
  * band around the mask: dilate(mask, w) \\ erode(mask, w),
  * Boundary Pixel Difference (BPD): mean |RGB difference| of neighbouring pixel
    pairs (4-neighbourhood) with one pixel inside and one outside the mask; on the
    synthetic set also the BPD of the original and the excess bpd - bpd_ref,
  * changes outside the mask: `raw` vs `image` outside the mask dilated by 2 px
    (MAE, PSNR, fraction of pixels changed by more than `change_thr` in any channel).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from skimage.metrics import structural_similarity

from src.data.masks import dilate, erode


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()) if a.size else float("nan")
    return float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def psnr_masked(ref, out, mask) -> float:
    return _psnr(ref[mask], out[mask])


def ssim_masked(ref, out, mask) -> float:
    _, smap = structural_similarity(ref, out, channel_axis=2, data_range=255, full=True)
    return float(smap.mean(axis=2)[mask].mean())


def band(mask, width: int) -> np.ndarray:
    return dilate(mask, width) & ~erode(mask, width)


def boundary_pixel_difference(img, mask) -> float:
    """Mean |ΔRGB| (0-255) of neighbour pairs crossing the mask boundary."""
    x = img.astype(np.float32)
    m = mask.astype(bool)
    diffs = []
    for axis in (0, 1):
        a, b = (slice(None, -1), slice(1, None))
        sa = (a, slice(None)) if axis == 0 else (slice(None), a)
        sb = (b, slice(None)) if axis == 0 else (slice(None), b)
        cross = m[sa] != m[sb]
        if cross.any():
            diffs.append(np.abs(x[sa] - x[sb]).mean(axis=2)[cross])
    return float(np.concatenate(diffs).mean()) if diffs else float("nan")


def outside_change(image, raw, mask, change_thr=8, margin=2) -> dict:
    outside = ~dilate(mask, margin)
    d = np.abs(image.astype(np.int16) - raw.astype(np.int16))
    if not outside.any():
        return {"out_mae": float("nan"), "out_psnr": float("nan"), "out_changed_frac": float("nan")}
    return {"out_mae": float(d[outside].mean()),
            "out_psnr": _psnr(image[outside], raw[outside]),
            "out_changed_frac": float((d.max(axis=2)[outside] > change_thr).mean())}


class LPIPSMetric:
    """LPIPS (AlexNet) with a spatial map: one forward pass gives mask, band and full-image values."""

    def __init__(self, device: str | None = None, net: str = "alex"):
        import os

        import lpips
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # The LPIPS linear-layer weights (shipped with the lpips package) use the legacy pickle
        # format that torch>=2.6 refuses by default (weights_only=True). The file comes from the
        # installed package, so it is loaded explicitly with weights_only=False.
        self.net = lpips.LPIPS(pretrained=False, net=net, spatial=True, verbose=False)
        w = os.path.join(os.path.dirname(lpips.__file__), "weights", "v0.1", f"{net}.pth")
        missing, _ = self.net.load_state_dict(torch.load(w, map_location="cpu", weights_only=False), strict=False)
        assert not [k for k in missing if k[:3] == "lin" and k[3].isdigit()], f"LPIPS weights not loaded: {missing[:3]}"
        self.net = self.net.to(self.device).eval()

    @staticmethod
    def _t(img):
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float() / 127.5 - 1

    @torch.no_grad()
    def map(self, ref, out) -> np.ndarray:
        m = self.net(self._t(ref).to(self.device), self._t(out).to(self.device))
        return m[0, 0].float().cpu().numpy()

    def __call__(self, ref, out, mask, dilate_px=4, band_px=8) -> dict:
        mp = self.map(ref, out)
        md = dilate(mask, dilate_px)
        bd = band(mask, band_px)
        return {"lpips_mask": float(mp[md].mean()), "lpips_band": float(mp[bd].mean()),
                "lpips_full": float(mp.mean())}


def per_image_metrics(image, raw, mask, lp: LPIPSMetric | None, has_target: bool,
                      lpips_dilate=4, band_px=8, change_thr=8) -> dict:
    from src.eval.compose import compose
    out = compose(image, raw, mask)
    r = {"bpd": boundary_pixel_difference(out, mask)}
    r.update(outside_change(image, raw, mask, change_thr))
    if has_target:  # synthetic: `image` is the true original under the mask
        r["psnr_mask"] = psnr_masked(image, out, mask)
        r["ssim_mask"] = ssim_masked(image, out, mask)
        r["bpd_ref"] = boundary_pixel_difference(image, mask)
        r["bpd_excess"] = r["bpd"] - r["bpd_ref"]
        if lp is not None:
            r.update(lp(image, out, mask, lpips_dilate, band_px))
    return r
