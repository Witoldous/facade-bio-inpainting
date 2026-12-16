"""Resizing whole photos to 768x576 (4:3), no crops/patches."""
from __future__ import annotations

import cv2
import numpy as np


def target_size(w: int, h: int, size=(768, 576)) -> tuple[int, int]:
    """Landscape photos -> (768, 576), portrait -> (576, 768)."""
    W, H = size
    return (W, H) if w >= h else (H, W)


def fix_aspect(img: np.ndarray, mask: np.ndarray, tw: int, th: int, mode: str, tol: float):
    """Brings the aspect ratio to tw:th. Returns (img, mask, note or '')."""
    h, w = img.shape[:2]
    r, rt = w / h, tw / th
    if abs(r / rt - 1) <= tol or mode == "stretch":
        return img, mask, ("" if abs(r / rt - 1) <= tol else f"stretch {w}x{h}")
    if mode == "crop":  # minimal border trim to 4:3 (the whole photo stays, no patches)
        if r > rt:
            nw = round(h * rt); x0 = (w - nw) // 2
            return img[:, x0:x0 + nw], mask[:, x0:x0 + nw], f"crop {w}x{h}->{nw}x{h}"
        nh = round(w / rt); y0 = (h - nh) // 2
        return img[y0:y0 + nh], mask[y0:y0 + nh], f"crop {w}x{h}->{w}x{nh}"
    if mode == "pad":  # mirror padding
        if r > rt:
            nh = round(w / rt); p = nh - h
            pads = ((p // 2, p - p // 2), (0, 0))
        else:
            nw = round(h * rt); p = nw - w
            pads = ((0, 0), (p // 2, p - p // 2))
        img = np.pad(img, pads + ((0, 0),), mode="reflect")
        mask = np.pad(mask, pads, mode="constant")
        return img, mask, f"pad {w}x{h}"
    raise ValueError(f"unknown aspect_mode: {mode}")


def resize_pair(img: np.ndarray, mask: np.ndarray, size=(768, 576), mode="crop", tol=0.02):
    """Resizes the image (INTER_AREA, i.e. no aliasing when downscaling) and the mask.

    The mask is resized as a coverage fraction and thresholded at 0.5, which preserves
    stain area better than NEAREST under strong downscaling.
    """
    h, w = img.shape[:2]
    tw, th = target_size(w, h, size)
    img, mask, note = fix_aspect(img, mask, tw, th, mode, tol)
    interp = cv2.INTER_AREA if img.shape[1] >= tw else cv2.INTER_CUBIC
    img_r = cv2.resize(img, (tw, th), interpolation=interp)
    m_r = cv2.resize(mask.astype(np.float32), (tw, th), interpolation=cv2.INTER_AREA
                     if mask.shape[1] >= tw else cv2.INTER_LINEAR) >= 0.5
    return img_r, m_r, note
