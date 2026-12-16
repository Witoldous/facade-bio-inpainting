"""Baseline: classical OpenCV inpainting (Telea 2004, optionally Navier-Stokes)."""
from __future__ import annotations

import cv2
import numpy as np

from src.models.base import Inpainter, register


@register("telea")
class TeleaInpainter(Inpainter):
    def __init__(self, radius: int = 5, method: str = "telea"):
        self.radius = int(radius)
        self.flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return cv2.inpaint(image, mask.astype(np.uint8) * 255, self.radius, self.flag)


@register("navier_stokes")
class NSInpainter(TeleaInpainter):
    def __init__(self, radius: int = 5):
        super().__init__(radius, "ns")
