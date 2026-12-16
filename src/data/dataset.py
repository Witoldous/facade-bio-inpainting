"""Training set: whole 768x576 photos, a new synthetic mask every epoch.

Every __getitem__ call samples a fresh mask (seed = seed, epoch, index), so the
same 2019 photos give a different task every epoch. Augmentation: horizontal
flip, slight rotation (±rot_deg, mirrored borders), small changes of brightness,
contrast and saturation.

Returns a dict:
  image  - float32 3xHxW in [-1, 1] (target),
  mask   - float32 1xHxW, 1 = region to fill,
  masked - image with the mask region zeroed,
  mold   - float32 1xHxW, GT mold mask (for reference),
  stem   - photo name.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.io import read_image, read_mask
from src.data.masks import MaskGenerator, build_shape_bank


class InpaintTrainDataset(Dataset):
    def __init__(self, processed_dir, stems, seed=0, augment=True, rot_deg=5.0,
                 mask_gen: MaskGenerator | None = None, preload=False, bank_stems=None):
        self.dir = processed_dir
        self.stems = list(stems)
        self.seed, self.augment, self.rot_deg = seed, augment, rot_deg
        self.epoch = 0
        self.cache = {}
        if preload:  # 2019 photos at 768x576 take about 2.7 GB RAM
            for s in self.stems:
                self.cache[s] = self._load(s)
        if mask_gen is None:
            bank_src = bank_stems if bank_stems is not None else self.stems
            molds = [read_mask(self.dir / "masks" / f"{s}.png") for s in bank_src]
            mask_gen = MaskGenerator(bank=build_shape_bank(molds))
        self.mask_gen = mask_gen

    def set_epoch(self, epoch: int) -> None:
        """Call at the start of every epoch so masks differ between epochs but stay reproducible."""
        self.epoch = epoch

    def __len__(self):
        return len(self.stems)

    def _load(self, s):
        return read_image(self.dir / "images" / f"{s}.png"), read_mask(self.dir / "masks" / f"{s}.png")

    def _augment(self, rng, img, mold):
        if rng.random() < 0.5:
            img, mold = img[:, ::-1], mold[:, ::-1]
        if self.rot_deg > 0 and rng.random() < 0.5:
            H, W = mold.shape
            M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-self.rot_deg, self.rot_deg), 1.0)
            img = cv2.warpAffine(np.ascontiguousarray(img), M, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
            mold = cv2.warpAffine(np.ascontiguousarray(mold).astype(np.uint8), M, (W, H),
                                  flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101) > 0
        x = np.ascontiguousarray(img).astype(np.float32) / 255.0
        # brightness, contrast, saturation (mild, so the plaster keeps its character)
        x = x * rng.uniform(0.9, 1.1) + rng.uniform(-0.04, 0.04)
        mean = x.mean()
        x = (x - mean) * rng.uniform(0.9, 1.1) + mean
        gray = x.mean(axis=2, keepdims=True)
        x = gray + (x - gray) * rng.uniform(0.9, 1.1)
        return np.clip(x, 0, 1), np.ascontiguousarray(mold)

    def __getitem__(self, i):
        s = self.stems[i]
        img, mold = self.cache.get(s) or self._load(s)
        rng = np.random.default_rng([self.seed, self.epoch, i])
        if self.augment:
            x, mold = self._augment(rng, img, mold)
        else:
            x = img.astype(np.float32) / 255.0
        mask, _ = self.mask_gen.sample(rng, mold)
        image = torch.from_numpy(x * 2 - 1).permute(2, 0, 1).float()
        m = torch.from_numpy(mask.astype(np.float32))[None]
        return {"image": image, "mask": m, "masked": image * (1 - m),
                "mold": torch.from_numpy(mold.astype(np.float32))[None], "stem": s}


class OrientationBatchSampler(torch.utils.data.Sampler):
    """Batches of a single orientation (768x576 or 576x768), since whole photos are never cropped.

    Usage: DataLoader(ds, batch_sampler=OrientationBatchSampler(ds, batch_size=4, seed=0))
    and sampler.set_epoch(e) together with ds.set_epoch(e). Not needed with batch_size=1 (SD/LoRA).
    """

    def __init__(self, ds: InpaintTrainDataset, batch_size: int, seed=0, drop_last=True):
        from PIL import Image
        self.bs, self.seed, self.drop_last, self.epoch = batch_size, seed, drop_last, 0
        self.groups: dict[bool, list[int]] = {True: [], False: []}
        for i, s in enumerate(ds.stems):
            with Image.open(ds.dir / "images" / f"{s}.png") as im:
                self.groups[im.width >= im.height].append(i)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _batches(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        out = []
        for idx in self.groups.values():
            idx = list(rng.permutation(idx))
            for k in range(0, len(idx), self.bs):
                b = idx[k:k + self.bs]
                if len(b) == self.bs or not self.drop_last:
                    out.append([int(x) for x in b])
        rng.shuffle(out)
        return out

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return len(self._batches())
