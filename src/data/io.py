"""Reading images and masks, and the common on-disk file format.

Format used across the repository:
  * image: RGB uint8 PNG,
  * mask: single-channel uint8 PNG, 255 = region to fill / mold, 0 = everything else,
  * in memory: image HxWx3 uint8, mask HxW bool.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGE_DIR_NAMES = ("images", "image", "imgs", "img", "zdjecia", "photos", "JPEGImages", "rgb")
MASK_DIR_NAMES = ("masks", "mask", "labels", "label", "maski", "annotations", "gt", "SegmentationClass")
MASK_SUFFIXES = ("_mask", "-mask", "_gt", "_label", "_m")


def list_images(d: Path) -> list[Path]:
    return sorted(p for p in Path(d).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)


def detect_dirs(raw_dir: Path, images_subdir: str | None = None, masks_subdir: str | None = None):
    """Finds the image and mask directories of the dataset. Returns (images_dir, masks_dir)."""
    raw_dir = Path(raw_dir)

    def pick(explicit, names, what):
        if explicit:
            p = raw_dir / explicit
            if not p.is_dir():
                raise FileNotFoundError(f"Missing {what} directory: {p}")
            return p
        subdirs = {p.name.lower(): p for p in raw_dir.iterdir() if p.is_dir()}
        for n in names:
            if n.lower() in subdirs:
                return subdirs[n.lower()]
        return None

    img_dir = pick(images_subdir, IMAGE_DIR_NAMES, "image")
    mask_dir = pick(masks_subdir, MASK_DIR_NAMES, "mask")
    if img_dir is None or mask_dir is None:
        found = sorted(p.name for p in raw_dir.iterdir() if p.is_dir())
        raise FileNotFoundError(
            f"Could not recognise the directory layout of {raw_dir} (subdirectories: {found}). "
            "Set images_subdir and masks_subdir in configs/local.yaml.")
    return img_dir, mask_dir


def find_pairs(img_dir: Path, mask_dir: Path) -> tuple[list[tuple[Path, Path | None]], int]:
    """Matches masks to images by file name (any extension, also with a _mask-like suffix)."""
    masks: dict[str, Path] = {}
    for p in list_images(mask_dir):
        masks.setdefault(p.stem, p)
    pairs, missing = [], 0
    for p in list_images(img_dir):
        m = masks.get(p.stem)
        if m is None:
            m = next((masks[p.stem + s] for s in MASK_SUFFIXES if p.stem + s in masks), None)
        missing += m is None
        pairs.append((p, m))
    return pairs, missing


def read_image(path: Path) -> np.ndarray:
    from PIL import ImageOps
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # camera/phone photos may carry an EXIF rotation
    return np.asarray(img.convert("RGB"))


def read_raw_mask(path: Path) -> np.ndarray:
    """GT mask in any common format -> HxW bool (True = mold).

    Handles 0/255 masks, class-index masks (0/1, 0/2, palette: anything > 0 is mold)
    and colour annotations (luminance > 127).
    """
    m = Image.open(path)
    if m.mode in ("P", "1", "L", "I", "I;16"):
        a = np.asarray(m)
    else:  # RGB/RGBA colour annotation
        a = np.asarray(m.convert("L"))
    if m.mode == "P" or a.max() < 16:  # class indices (0/1, 0/2, palette)
        return a > 0
    return a > 127


def read_mask(path: Path) -> np.ndarray:
    """Mask in the repository format (0/255) -> HxW bool."""
    return np.asarray(Image.open(path).convert("L")) > 127


def write_image(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img.astype(np.uint8)).save(path, compress_level=3)


def write_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(bool) * 255).astype(np.uint8)).save(path, compress_level=3)
