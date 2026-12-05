"""Download, cache, and split the MTNeuro X-ray volumes."""
import os
import time

import numpy as np

from . import config as C


def _region_paths(region, data_dir=C.DATA_DIR):
    return (os.path.join(data_dir, f"{region}_image.npy"),
            os.path.join(data_dir, f"{region}_labels.npy"))


def _cutout(arr, z0, z1, ys, xs, retries=5):
    for attempt in range(retries):
        try:
            return np.asarray(arr[z0:z1, ys[0]:ys[1], xs[0]:xs[1]])
        except Exception as e:  # network hiccups are common on big pulls
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"  cutout failed ({e!r}); retrying in {wait}s")
            time.sleep(wait)


def download(regions=None, data_dir=C.DATA_DIR, chunk=32, force=False):
    """Pull image + label cutouts for each region and cache them as .npy.

    Saves `<region>_image.npy` (uint8, Z x Y x X) and `<region>_labels.npy`
    (uint8, same shape) covering C.Z_RANGE.
    """
    from intern import array  # imported lazily so the rest works offline

    regions = regions or list(C.REGIONS)
    os.makedirs(data_dir, exist_ok=True)
    img_arr = array(C.IMAGE_URI, boss_config=C.BOSS_CONFIG)
    lab_arr = array(C.LABEL_URI, boss_config=C.BOSS_CONFIG)
    z0, z1 = C.Z_RANGE

    for region in regions:
        img_path, lab_path = _region_paths(region, data_dir)
        if not force and os.path.exists(img_path) and os.path.exists(lab_path):
            print(f"[{region}] cached, skipping")
            continue
        ys, xs = C.REGIONS[region]
        imgs, labs = [], []
        for zs in range(z0, z1, chunk):
            ze = min(zs + chunk, z1)
            print(f"[{region}] z {zs}-{ze}")
            imgs.append(_cutout(img_arr, zs, ze, ys, xs))
            labs.append(_cutout(lab_arr, zs, ze, ys, xs))
        img = np.concatenate(imgs).astype(np.uint8)
        lab = np.concatenate(labs)
        if lab.max() >= C.NUM_CLASSES:
            raise ValueError(f"[{region}] unexpected label value {lab.max()}")
        np.save(img_path, img)
        np.save(lab_path, lab.astype(np.uint8))
        print(f"[{region}] saved {img.shape}")


def load_region(region, data_dir=C.DATA_DIR):
    img_path, lab_path = _region_paths(region, data_dir)
    if not os.path.exists(img_path):
        raise FileNotFoundError(
            f"{img_path} missing. Run `python -m mtxray.download` first.")
    return np.load(img_path), np.load(lab_path)


def load_split(split, scheme=C.DEFAULT_SPLIT, regions=C.DEFAULT_REGION_SET,
               data_dir=C.DATA_DIR, train_frac=1.0):
    """Return (images, labels, meta) for one split, stacked over regions.

    images: (N, H, W) uint8, labels: (N, H, W) uint8,
    meta: list of (region, z) for each slice.

    `train_frac` < 1 keeps an evenly spaced subset of the training slices
    (for the data-scaling experiment). It only applies to the train split.
    """
    if isinstance(regions, str):
        regions = C.REGION_SETS[regions]
    zs, ze = C.SPLITS[scheme][split]
    z_offset = C.Z_RANGE[0]
    imgs, labs, meta = [], [], []
    for region in regions:
        img, lab = load_region(region, data_dir)
        z_idx = np.arange(zs, ze)
        if split == "train" and train_frac < 1.0:
            n = max(1, int(round(len(z_idx) * train_frac)))
            z_idx = z_idx[np.linspace(0, len(z_idx) - 1, n).round().astype(int)]
        imgs.append(img[z_idx - z_offset])
        labs.append(lab[z_idx - z_offset])
        meta += [(region, int(z)) for z in z_idx]
    return np.concatenate(imgs), np.concatenate(labs), meta


def normalize_slices(imgs):
    """Per-slice z-score normalization (counteracts brightness drift in z)."""
    x = imgs.astype(np.float32)
    mu = x.mean(axis=(1, 2), keepdims=True)
    sd = x.std(axis=(1, 2), keepdims=True) + 1e-6
    return (x - mu) / sd
