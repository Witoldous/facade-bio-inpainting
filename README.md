# facade-bio-inpainting

Code for the master's thesis *"Generative models for digital removal of biological corrosion from images of building facades"* (*Badanie możliwości wykorzystania modeli generatywnych do cyfrowego usuwania korozji biologicznej z obrazów elewacji budynków*).

The thesis compares inpainting models (OpenCV Telea, LaMa, fine-tuned LaMa, a custom U-Net + PatchGAN GAN, SD 1.5 Inpainting, SD 1.5 + LoRA) on shared data with a single evaluation pipeline. Photos, weights and results stay out of the repository (`.gitignore`); the repository holds code, configuration and the fixed `splits/`.

## Layout

```
configs/data.yaml      paths and settings (local overrides: configs/local.yaml, git-ignored)
src/data/              I/O, 768x576 resizing, split, mask generator, benchmarks, training Dataset
src/eval/              per-image metrics, FID/KID, statistics (Wilcoxon + Holm), grids, model runner
src/models/base.py     common Inpainter interface + model registry
src/models/telea/      OpenCV baseline (Telea, Navier-Stokes)
src/models/{lama,sd,gan}/   further models
src/segmentation/      mold segmenter interface (plugged in at the end, stage 6)
scripts/               entry points (see below)
splits/                train.txt, val.txt, test.txt, meta.json  (COMMITTED)
tests/                 unit tests (pytest)
```

## Installation (uv)

Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`. On Linux and Windows PyTorch is installed from the CUDA 12.6 index (RTX 2060 Super).

```bash
# uv: https://docs.astral.sh/uv/getting-started/installation/
curl -LsSf https://astral.sh/uv/install.sh | sh

uv sync                                   # creates .venv (Python 3.12) and installs everything from uv.lock
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
uv run pytest -q                          # 10 fast tests
uv run bash scripts/smoke_test.sh         # the whole pipeline on synthetic data, about 1-2 min
```

To add a dependency: `uv add <name>` (e.g. `uv add diffusers peft` for the diffusion models), which updates `pyproject.toml` and `uv.lock`; commit both. Run every script below with `uv run python ...` (or plain `python` after `source .venv/bin/activate`).

The first evaluation run downloads AlexNet weights (LPIPS, about 230 MB) and InceptionV3 (FID, about 100 MB).

## Steps on the real data

The dataset path is set in `configs/data.yaml` (`raw_dir: /home/ee/Desktop/test_anot/dataset`). The script looks for subdirectories with images (`images`, `imgs`, `img`, …) and masks (`masks`, `labels`, …); if they are named differently, put them in `configs/local.yaml`:

```yaml
images_subdir: my_images
masks_subdir: my_masks
```

```bash
# 0. report only: directory layout, aspect ratios, mask values
uv run python scripts/prepare_data.py --dry_run

# 1. resize whole photos to 768x576 (portrait 576x768), no crops
uv run python scripts/prepare_data.py --workers 8
#    -> data/processed/{images,masks}/, manifest.csv, stats.json, stats.png

# 2. fixed 70/15/15 split, stratified by mold amount
uv run python scripts/make_splits.py          # optionally --group_regex, see below
git add splits && git commit -m "Add fixed data split"

# 3. fixed evaluation sets
uv run python scripts/make_benchmarks.py
#    -> data/benchmarks/{synthetic_val,synthetic_test,real_val,real_test}/

# 4. baseline + evaluation
uv run python scripts/run_inference.py --model telea --bench synthetic_test real_test
uv run python scripts/evaluate.py --runs telea --bench synthetic_test real_test
#    -> results/summary/<benchmark>/main_table.md, summary.csv, wilcoxon.csv, grid.png
```

**Splitting by building.** If the building can be read from the file name (e.g. `house12_003.jpg`), set `split.group_regex` (e.g. `"^(.+?)_\\d+$"`). Photos of the same wall then never end up in both train and test. Without it the split is random per photo.

## Data

- **Resolution:** the whole photo is resized to 768×576 (4:3); both sides are divisible by 64 (required by SD). Portrait photos become 576×768. Photos that are not 4:3 (2% tolerance) are minimally trimmed to 4:3 (`aspect_mode: crop`; alternatives: `stretch`, `pad`); `stats.json` reports how many.
- **Masks:** 0/255 PNG, 255 = mold / region to fill. Input masks may be 0/255, 0/1, palette or colour (`src/data/io.py:read_raw_mask`).
- **Training masks** (`src/data/masks.py`, `src/data/dataset.py`): resampled every epoch (`ds.set_epoch(e)`), placed only on healthy wall (mold dilated by 8 px is excluded). Shapes: GT masks from other training photos (40%), blobs (30%), brush strokes (30%); small/medium/large sizes in a 40/40/20 ratio. Augmentation: flip, ±5° rotation, ±10% brightness/contrast/saturation. `OrientationBatchSampler` builds single-orientation batches.
- **Benchmarks:**
  - `synthetic_*`: a photo of the split + a mask on healthy wall, one per size bin (small <5%, medium 5–20%, large >20% of the image). The original under the mask is known.
  - `real_*`: real mold, GT mask dilated by 6 px. No clean version exists.

## Model contract

A model implements `src/models/base.py:Inpainter` and registers itself with `@register("name")`:

```python
@register("lama")
class LamaInpainter(Inpainter):
    def setup(self): ...                       # load weights
    def inpaint(self, image, mask):            # HxWx3 uint8, HxW bool
        return raw                             # HxWx3 uint8, RAW output, not pasted into the original
```

Then `scripts/run_inference.py --model lama --run lama --bench ...` writes `results/<run>/<benchmark>/raw/<id>.png`, `timing.csv` (time, peak GPU memory) and `run.json`. A model with its own inference script can simply write files in this layout. Compositing with the original is done by the pipeline, and changes outside the mask are measured on the raw output.

## Metrics (`src/eval/metrics.py`)

| Evaluation | Metric | Set |
|---|---|---|
| a) statistical similarity | **LPIPS in the mask** (AlexNet, spatial map averaged inside the mask dilated by 4 px), the main metric; PSNR and SSIM in the mask; full-image LPIPS | synthetic |
| a) distribution | FID and KID (InceptionV3, pool3) on whole composited photos; reference: originals (synthetic) or healthy train photos (real) | both |
| b) boundary | Boundary Pixel Difference: mean \|ΔRGB\| of neighbouring pixels across the mask boundary; on synthetic also the excess over the original (`bpd_excess`); LPIPS in a ±8 px band around the boundary | BPD: both, band: synthetic |
| c) segmenter | fraction of mask pixels still classified as mold, whether the photo still has mold (`--segmenter module:Class`, interface in `src/segmentation/interface.py`) | both |
| d) visual | `scripts/make_blind_eval.py`: anonymised sheets (A, B, C…), separate key, ranking | both |
| unmasked area | MAE, PSNR and fraction of pixels changed by >8 outside the mask, on the raw output | both |
| complexity | time per image (with warm-up and CUDA sync), peak GPU memory, number of parameters | — |

Every metric is reported separately for small, medium and large masks and pooled, with mean, median and 95% bootstrap confidence interval. Model pairs are compared with the Wilcoxon signed-rank test and Holm correction (`wilcoxon.csv`, with rank-biserial effect size).

Note: FID on a few hundred images is biased, so it is compared only at equal sample counts, and KID is reported as a more reliable measure for small sets.
