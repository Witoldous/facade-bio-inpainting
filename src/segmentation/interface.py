"""Mold segmenter interface (evaluation c). The segmenter from the BSc thesis is plugged in at the end.

To plug it in, a class with a predict() method is enough:

    class MySegmenter(MoldSegmenter):
        def __init__(self, weights="..."): ...
        def predict(self, image):            # HxWx3 uint8 RGB
            return prob                       # HxW float32 in [0, 1], 1 = mold

and run the evaluation with  --segmenter src.segmentation.my_module:MySegmenter
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod

import cv2
import numpy as np

from src.data.masks import dilate


class MoldSegmenter(ABC):
    threshold: float = 0.5

    @abstractmethod
    def predict(self, image: np.ndarray) -> np.ndarray: ...


def load_segmenter(spec: str | None, **kwargs) -> MoldSegmenter | None:
    """'package.module:Class' -> instance; None while the segmenter is not ready yet."""
    if not spec:
        return None
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)(**kwargs)


def segmentation_metrics(seg: MoldSegmenter, out: np.ndarray, mask: np.ndarray, image: np.ndarray | None = None,
                         min_region_px: int = 64, region_dilate: int = 8) -> dict:
    """How much mold the segmenter still sees in the filled region.

    seg_residual_frac - fraction of mask pixels classified as mold after inpainting,
    seg_detected      - 1 if the region (mask + margin) contains a connected mold blob
                        larger than min_region_px, i.e. "the photo still has mold",
    seg_input_frac    - the same on the input (reference: how much is detected before).
    """
    pred = seg.predict(out) >= seg.threshold
    area = dilate(mask, region_dilate)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((pred & area).astype(np.uint8), connectivity=8)
    big = (stats[1:, cv2.CC_STAT_AREA] >= min_region_px).any() if n > 1 else False
    r = {"seg_residual_frac": float(pred[mask].mean()), "seg_detected": int(big),
         "seg_pred_frac_image": float(pred.mean())}
    if image is not None:
        r["seg_input_frac"] = float((seg.predict(image) >= seg.threshold)[mask].mean())
    return r
