"""Classical per-pixel baselines on hand-crafted features.

python -m mtxray.train_classical --model logreg
python -m mtxray.train_classical --model rf --per-class 40000

Training pixels are sampled class-balanced (fixed count per class) because
using every pixel is slow and dominated by background. Validation/test are
evaluated on every pixel.
"""
import argparse
import os
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data import load_split, normalize_slices
from .features import volume_features
from .metrics import confusion, format_scores, save_scores, scores


def sample_features(imgs, labs, per_class, rng, batch=16):
    """Class-balanced pixel sample -> (features, labels).

    Picks pixel indices from the labels first, then computes features slice
    chunk by slice chunk and gathers only the sampled pixels. Never holds the
    full (N, H, W, F) feature volume in memory (~5 GB for the train split).
    """
    yf = labs.ravel()
    hw = labs.shape[1] * labs.shape[2]
    idx = []
    for c in range(C.NUM_CLASSES):
        cidx = np.flatnonzero(yf == c)
        if len(cidx) == 0:
            continue
        idx.append(rng.choice(cidx, size=min(per_class, len(cidx)), replace=False))
    idx = np.sort(np.concatenate(idx))
    slice_id, pix = idx // hw, idx % hw
    Xs = None
    for s0 in range(0, len(imgs), batch):
        sel = (slice_id >= s0) & (slice_id < s0 + batch)
        if not sel.any():
            continue
        X = volume_features(normalize_slices(imgs[s0:s0 + batch]))
        X = X.reshape(-1, X.shape[-1])
        if Xs is None:
            Xs = np.empty((len(idx), X.shape[1]), np.float32)
        Xs[sel] = X[(slice_id[sel] - s0) * hw + pix[sel]]
    return Xs, yf[idx]


def evaluate(model, imgs, labs, batch=8):
    cm = np.zeros((C.NUM_CLASSES, C.NUM_CLASSES), np.int64)
    preds = []
    for i in range(0, len(imgs), batch):
        X = volume_features(normalize_slices(imgs[i:i + batch]))
        p = model.predict(X.reshape(-1, X.shape[-1])).reshape(labs[i:i + batch].shape)
        cm += confusion(labs[i:i + batch], p)
        preds.append(p.astype(np.uint8))
    return scores(cm), np.concatenate(preds)


def build(name, seed):
    if name == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, C=1.0))
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, max_depth=20,
                                      min_samples_leaf=5, n_jobs=-1,
                                      random_state=seed)
    raise ValueError(name)


def main(a):
    rng = np.random.default_rng(a.seed)
    tag = f"{a.model}_{a.regions}_{a.split}_frac{a.train_frac}_s{a.seed}"
    out = os.path.join(C.RUNS_DIR, tag)
    os.makedirs(out, exist_ok=True)

    t = time.time()
    imgs, labs, _ = load_split("train", a.split, regions=a.regions, train_frac=a.train_frac)
    Xs, ys = sample_features(imgs, labs, a.per_class, rng)
    print(f"train pixels {len(ys)} x {Xs.shape[1]} features "
          f"({len(imgs)} slices) in {time.time()-t:.0f}s")

    model = build(a.model, a.seed)
    t = time.time()
    model.fit(Xs, ys)
    train_time = time.time() - t
    print(f"fit in {train_time:.0f}s")

    results = {"model": a.model, "arch": a.model, "loss": "-", "regions": a.regions,
               "split": a.split, "seed": a.seed, "n_features": int(Xs.shape[1]), "train_frac": a.train_frac,
               "train_slices": len(imgs), "train_time_s": train_time}
    for split in ("val", "test"):
        imgs_e, labs_e, _ = load_split(split, a.split, regions=a.regions)
        t = time.time()
        s, preds = evaluate(model, imgs_e, labs_e)
        s["infer_time_s"] = time.time() - t
        s["infer_ms_per_slice"] = 1000 * s["infer_time_s"] / len(imgs_e)
        results[split] = s
        print(f"[{split}] {format_scores(s)}")
        np.save(os.path.join(out, f"{split}_pred.npy"), preds)
    save_scores(os.path.join(out, "results.json"), results)
    joblib.dump(model, os.path.join(out, "model.joblib"))
    print(f"saved to {out}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    p.add_argument("--regions", default=C.DEFAULT_REGION_SET, choices=list(C.REGION_SETS))
    p.add_argument("--split", default=C.DEFAULT_SPLIT, choices=list(C.SPLITS))
    p.add_argument("--per-class", type=int, default=25000)
    p.add_argument("--train-frac", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
