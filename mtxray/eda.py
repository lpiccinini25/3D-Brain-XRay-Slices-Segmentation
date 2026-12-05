"""python -m mtxray.eda  -> class balance per split/region, sample overlays,
and per-slice brightness drift. Figures go to runs/eda/."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from . import config as C
from .data import load_region, load_split

LABEL_CMAP = ListedColormap(["black", "red", "lime", "deepskyblue"])


def class_fractions(labels):
    counts = np.bincount(labels.ravel(), minlength=C.NUM_CLASSES)
    return counts / counts.sum()


def main(scheme):
    out = os.path.join(C.RUNS_DIR, "eda")
    os.makedirs(out, exist_ok=True)

    print(f"Split scheme: {scheme} {C.SPLITS[scheme]}\n")
    header = f"{'':<18}" + "".join(f"{n:>12}" for n in C.CLASS_NAMES) + f"{'slices':>9}"
    print(header)
    for split in ("train", "val", "test"):
        _, labs, meta = load_split(split, scheme)
        fr = class_fractions(labs)
        print(f"{split:<18}" + "".join(f"{100*v:>11.2f}%" for v in fr) + f"{len(meta):>9}")
    for region in C.REGIONS:
        _, lab = load_region(region)
        fr = class_fractions(lab)
        print(f"{'region:' + region:<18}" + "".join(f"{100*v:>11.2f}%" for v in fr)
              + f"{lab.shape[0]:>9}")
    _, lab_all, _ = zip(*[(None, load_region(r)[1], None) for r in C.REGIONS])
    fr = class_fractions(np.concatenate(lab_all))
    print(f"{'ALL':<18}" + "".join(f"{100*v:>11.2f}%" for v in fr))

    # Sample overlays: one mid-volume slice per region
    fig, axes = plt.subplots(2, len(C.REGIONS), figsize=(4 * len(C.REGIONS), 8))
    for j, region in enumerate(C.REGIONS):
        img, lab = load_region(region)
        k = img.shape[0] // 2
        axes[0, j].imshow(img[k], cmap="gray")
        axes[0, j].set_title(f"{region} z={C.Z_RANGE[0] + k}")
        axes[1, j].imshow(img[k], cmap="gray")
        axes[1, j].imshow(lab[k], cmap=LABEL_CMAP, vmin=0, vmax=3, alpha=0.4,
                          interpolation="nearest")
        for a in axes[:, j]:
            a.axis("off")
    axes[1, 0].set_title("red=vessel  green=cell  blue=axon", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "samples.png"), dpi=120)

    # Brightness drift along z
    fig, ax = plt.subplots(figsize=(8, 4))
    z = np.arange(*C.Z_RANGE)
    for region in C.REGIONS:
        img, _ = load_region(region)
        ax.plot(z, img.reshape(img.shape[0], -1).mean(1), label=region)
    for split, (s, e) in C.SPLITS[scheme].items():
        ax.axvspan(s, e, alpha=0.08, label=f"{split} {s}-{e}")
    ax.set_xlabel("z slice")
    ax.set_ylabel("mean intensity")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "brightness_drift.png"), dpi=120)
    print(f"\nFigures written to {out}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default=C.DEFAULT_SPLIT, choices=list(C.SPLITS))
    main(p.parse_args().split)
