import numpy as np


def compose(image: np.ndarray, raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Final result: the mask interior from the model, everything else from the original (hard composite)."""
    m = mask.astype(bool)[..., None]
    return np.where(m, raw, image).astype(np.uint8)
