# 3D X-Ray Brain Tissue Segmentation (MTNeuro)

Pixel-level 4-class segmentation (background / blood vessel / cell body /
myelinated axon) of synchrotron X-ray slices of mouse brain, using the
MTNeuro task-2 data on BossDB.

## Data

| | |
|---|---|
| Image | `bossdb://prasad/prasad2020/image` (uint8, 1.17 µm isotropic) |
| Labels | `bossdb://prasad/prasad_analysis/pixel_labels` (0=bg, 1=vessel, 2=cell, 3=axon) |
| Regions | four 256×256 crops: cortex, striatum, ventral pallidum, zona incerta |
| z extent | 110–470 (361 slices per region) |

Coordinates are from MTNeuro's `taskconfig/task2_2D_4class.json`; see `mtxray/config.py`.

**Splits:** contiguous z slabs, never random slices. The default `buffered`
scheme leaves a 10-slice gap at both boundaries:

| split | z | slices (×4 regions) | bg | vessel | cell | axon |
|---|---|---|---|---|---|---|
| train | 110–369 | 1040 | 56.2% | 3.9% | 6.3% | 33.6% |
| val | 380–409 | 120 | 53.9% | 3.2% | 7.0% | 35.9% |
| test | 420–470 | 204 | 51.3% | 3.4% | 6.1% | 39.2% |

MTNeuro's own split (`--split mtneuro`, train 110–379) has only ~1 slice between
train and val. Use it when you need numbers that compare directly with the paper.

Class balance differs a lot by region (cortex is 93% background with almost
no axons; VP is 67% axon). Mean intensity also drifts along z, and val/test are
brighter than train (`runs/eda/brightness_drift.png`). For that reason every
model works on per-slice z-scored images.

## Setup

```bash
pip install -r requirements.txt
# GPU: replace the CPU torch build with the CUDA one (RTX 50-series needs CUDA 12.8+)
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
```

## Usage

```bash
python -m mtxray.download                 # ~190 MB to data/, cached
python -m mtxray.eda                      # class balance + figures in runs/eda/

python -m mtxray.train_classical --model logreg
python -m mtxray.train_classical --model rf

python -m mtxray.train_deep --arch cnn
python -m mtxray.train_deep --arch unet --loss ce

python -m mtxray.experiments              # whole deep grid (~31 runs x ~10 min on an RTX 5060); resumable
python -m mtxray.report                   # tables + figures in runs/report/
```

Each run writes `runs/<tag>/results.json` (val + test metrics, timings,
confusion matrix) and `*_pred.npy` prediction volumes for error overlays.

### Experiments

| Experiment | Command flag |
|---|---|
| Architecture ladder | `train_classical --model {logreg,rf}`, `train_deep --arch {cnn,unet}` |
| Class-imbalance losses | `train_deep --loss {ce,wce,dice,ce_dice,focal}` |
| Data scaling | `--train-frac {0.05,0.1,0.25,0.5,1.0}` (evenly spaced subset of train slices) |
| Seeds / variance | `--seed N` |

## Metrics

Computed from the full-pixel confusion matrix (`mtxray/metrics.py`):
macro F1 (with and without background), per-class F1, per-class IoU, mIoU,
and foreground balanced accuracy (MTNeuro's metric). Pixel accuracy is
reported, but don't use it on its own: background dominates.

## Results so far

Test set, 3 regions (cortex, striatum, VP, matching the paper's 4-class setting), buffered split.
The full table is in `runs/report/summary.md`; regenerate it with `python -m mtxray.report`.

| Model | test macro F1 | bg | vessel | cell | axon | test mIoU |
|---|---|---|---|---|---|---|
| LogReg (25 features) | 0.704 | 0.820 | 0.618 | 0.680 | 0.696 | 0.548 |
| Random Forest (25 features) | 0.757 | 0.864 | 0.659 | 0.748 | 0.759 | 0.615 |
| U-Net from scratch, weighted CE | 0.882 | 0.958 | 0.800 | 0.852 | 0.921 | 0.795 |
| U-Net from scratch, CE | 0.896 | 0.960 | 0.831 | 0.876 | 0.917 | 0.815 |
| *Paper: 2D U-Net, EfficientNet-b7 encoder* | *0.90* | *0.97* | *0.82* | *0.87* | *0.94* | *0.74* |

The paper's axon IoU (0.60) can't be right next to its axon F1 of 0.94, since
IoU = F1/(2−F1) ≈ 0.89. So its mIoU of 0.74 is probably understated; compare on F1.

Random forest results stay flat (0.757–0.760) from 15 up to 780 training slices.
The pixel budget is fixed at 25k per class, so the hand-made features are what
limit it, not the amount of labeled data.

## Layout

```
mtxray/
  config.py           URIs, regions, split definitions
  data.py             download/cache, split loading, per-slice normalization
  features.py         Gaussian / gradient / LoG / local-std / Hessian features
  metrics.py          confusion-matrix metrics
  unet.py             U-Net, dilated CNN, dice + focal losses
  download.py, eda.py, train_classical.py, train_deep.py   entry points
```
