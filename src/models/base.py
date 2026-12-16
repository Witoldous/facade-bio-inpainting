"""Common model interface. Every model (Telea, LaMa, SD, GAN) implements Inpainter.

Contract:
  inpaint(image, mask) -> raw
    image: HxWx3 uint8 RGB (768x576 or 576x768), mask: HxW bool (True = fill),
    raw:   HxWx3 uint8 - the RAW model output at the same resolution,
           NOT pasted into the original. Compositing is done by the pipeline
           (src/eval/compose.py), and changes outside the mask are measured on `raw`.
Models without a notion of "raw output" (e.g. Telea) simply return their result;
the outside-mask change then comes out as 0, which is correct.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Inpainter(ABC):
    name: str = "base"
    device: str = "cpu"

    def setup(self) -> None:
        """Load weights (called once, before timing starts)."""

    @abstractmethod
    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray: ...

    def n_params(self) -> int | None:
        """Number of parameters (for the complexity table); None for non-learned methods."""
        return None

    def describe(self) -> dict:
        return {"name": self.name, "device": self.device, "n_params": self.n_params()}


REGISTRY: dict[str, type[Inpainter]] = {}


def register(name: str):
    def deco(cls):
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return deco


def get_model(name: str, **kwargs) -> Inpainter:
    import src.models.telea.model  # noqa: F401  (registration)
    # further models register themselves when their module is imported
    for mod in ("src.models.lama.model", "src.models.sd.model", "src.models.gan.model"):
        try:
            __import__(mod)
        except ModuleNotFoundError as e:
            if e.name != mod:  # the model exists but a dependency is missing -> show the error
                raise
    if name not in REGISTRY:
        raise KeyError(f"Unknown model {name!r}. Available: {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)
