"""Segmentation metrics computed from an accumulated confusion matrix."""
import json

import numpy as np

from .config import CLASS_NAMES, NUM_CLASSES


def confusion(y_true, y_pred, k=NUM_CLASSES):
    """k x k confusion matrix; rows = true class, cols = predicted class."""
    idx = y_true.astype(np.int64).ravel() * k + y_pred.astype(np.int64).ravel()
    return np.bincount(idx, minlength=k * k).reshape(k, k)


def scores(cm, class_names=CLASS_NAMES):
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), np.nan)
        recall = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
    return {
        "pixel_acc": float(tp.sum() / cm.sum()),
        "macro_f1": float(np.nanmean(f1)),
        "macro_f1_fg": float(np.nanmean(f1[1:])),   # excluding background
        "mean_iou": float(np.nanmean(iou)),
        "mean_iou_fg": float(np.nanmean(iou[1:])),
        "balanced_acc_fg": float(np.nanmean(recall[1:])),  # MTNeuro-style
        "per_class_f1": {n: float(v) for n, v in zip(class_names, f1)},
        "per_class_iou": {n: float(v) for n, v in zip(class_names, iou)},
        "confusion": cm.astype(np.int64).tolist(),
    }


def format_scores(s):
    lines = [
        f"pixel acc {s['pixel_acc']:.4f} | macro F1 {s['macro_f1']:.4f} "
        f"(fg {s['macro_f1_fg']:.4f}) | mIoU {s['mean_iou']:.4f} "
        f"(fg {s['mean_iou_fg']:.4f})",
        "  " + "  ".join(f"{n}: F1 {s['per_class_f1'][n]:.3f} IoU {s['per_class_iou'][n]:.3f}"
                         for n in s["per_class_f1"]),
    ]
    return "\n".join(lines)


def save_scores(path, payload):
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
