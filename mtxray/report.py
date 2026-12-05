"""python -m mtxray.report -> aggregates runs/*/results.json into
runs/report/summary.csv, summary.md and figures for the presentation."""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from . import config as C
from .data import load_split

OUT = os.path.join(C.RUNS_DIR, "report")

# Validated categorical slots (light): vessel, cell, axon. Background = neutral.
CLASS_COLORS = {"background": "#9c9c9c", "vessel": "#257de0", "cell": "#f47230",
                "axon": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]

# MTNeuro Table 2, 2D 4-class (noZI), EfficientNet-b7 encoder, 5 seeds.
PAPER = {
    "2D U-Net": {"f1": [0.97, 0.82, 0.87, 0.94], "f1_avg": 0.90, "iou_avg": 0.74},
    "MA-Net":   {"f1": [0.97, 0.83, 0.87, 0.94], "f1_avg": 0.90, "iou_avg": 0.78},
    "U-Net++":  {"f1": [0.97, 0.81, 0.85, 0.93], "f1_avg": 0.89, "iou_avg": 0.76},
    "PSPNet":   {"f1": [0.94, 0.54, 0.71, 0.91], "f1_avg": 0.78, "iou_avg": 0.62},
}

NICE = {"logreg": "LogReg", "rf": "Random Forest", "cnn": "Dilated CNN",
        "unet": "U-Net (scratch)"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.label.set_color(TEXT2)
    ax.xaxis.label.set_color(TEXT2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def model_name(r):
    if r.get("arch") == "smp_unet":
        return f"U-Net ({r.get('encoder')}, ImageNet)"
    return NICE.get(r.get("arch") or r.get("model"), r.get("arch"))


def load_runs():
    runs = []
    for p in sorted(glob.glob(os.path.join(C.RUNS_DIR, "*", "results.json"))):
        r = json.load(open(p))
        r["tag"] = os.path.basename(os.path.dirname(p))
        r.setdefault("arch", r.get("model"))
        r["name"] = model_name(r)
        runs.append(r)
    return runs


def group(runs, keys):
    g = defaultdict(list)
    for r in runs:
        g[tuple(r.get(k) for k in keys)].append(r)
    return g


def mean_std(rs, f):
    v = np.array([f(r) for r in rs])
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def summary_table(runs):
    rows = []
    keys = ("name", "loss", "regions", "split", "train_frac")
    for k, rs in group(runs, keys).items():
        row = dict(zip(keys, k))
        row["seeds"] = len(rs)
        row["train_slices"] = rs[0]["train_slices"]
        for m in ("macro_f1", "macro_f1_fg", "mean_iou", "pixel_acc"):
            row[m], row[m + "_sd"] = mean_std(rs, lambda r: r["test"][m])
        for c in C.CLASS_NAMES:
            row[f"f1_{c}"], _ = mean_std(rs, lambda r: r["test"]["per_class_f1"][c])
            row[f"iou_{c}"], _ = mean_std(rs, lambda r: r["test"]["per_class_iou"][c])
        row["val_macro_f1"], _ = mean_std(rs, lambda r: r["val"]["macro_f1"])
        row["params_M"] = rs[0].get("params", 0) / 1e6 if rs[0].get("params") else None
        row["train_time_s"], _ = mean_std(rs, lambda r: r["train_time_s"])
        row["infer_ms_per_slice"], _ = mean_std(
            rs, lambda r: r["test"].get("infer_ms_per_slice", np.nan))
        rows.append(row)
    rows.sort(key=lambda r: (r["regions"], r["split"], -r["train_frac"], r["macro_f1"]))
    return rows


def write_tables(rows):
    import csv
    cols = list(rows[0].keys())
    with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)

    def fmt(v, sd=None):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "-"
        return f"{v:.3f}" + (f" ± {sd:.3f}" if sd else "")

    lines = ["| Model | loss | regions | split | train slices | seeds | test macro F1 "
             "| bg | vessel | cell | axon | test mIoU | params (M) | train s | ms/slice |",
             "|" + "---|" * 15]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['loss']} | {r['regions']} | {r['split']} | {r['train_slices']} "
            f"| {r['seeds']} | {fmt(r['macro_f1'], r['macro_f1_sd'])} | "
            + " | ".join(fmt(r[f"f1_{c}"]) for c in C.CLASS_NAMES)
            + f" | {fmt(r['mean_iou'], r['mean_iou_sd'])} "
            f"| {fmt(r['params_M']) if r['params_M'] else '-'} | {r['train_time_s']:.0f} "
            f"| {fmt(r['infer_ms_per_slice'])} |")
    md = "\n".join(lines)
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write(md + "\n")
    print(md.replace("±", "+/-"))


def fig_ladder(rows):
    """Per-class test F1 for the full-data noZI/buffered runs (one per model, best loss)."""
    sel = [r for r in rows if r["regions"] == "noZI" and r["split"] == "buffered"
           and r["train_frac"] == 1.0]
    best = {}
    for r in sel:
        if r["name"] not in best or r["macro_f1"] > best[r["name"]]["macro_f1"]:
            best[r["name"]] = r
    models = sorted(best.values(), key=lambda r: r["macro_f1"])
    if not models:
        return
    names = [f"{m['name']}" + (f"\n[{m['loss']}]" if m["loss"] != "-" else "") for m in models]
    names.append("Paper 2D U-Net\n(EffNet-b7)")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w, gap = 0.19, 0.02
    x = np.arange(len(names))
    for i, c in enumerate(C.CLASS_NAMES):
        vals = [m[f"f1_{c}"] for m in models] + [PAPER["2D U-Net"]["f1"][i]]
        ax.bar(x + (i - 1.5) * (w + gap), vals, w, color=CLASS_COLORS[c], label=c,
               edgecolor="white", linewidth=0)
    mf = [m["macro_f1"] for m in models] + [PAPER["2D U-Net"]["f1_avg"]]
    for xi, v in zip(x, mf):
        ax.text(xi, 1.02, f"macro F1 {v:.3f}", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("test F1")
    ax.set_title("Per-class test F1, model ladder (3 regions, buffered split)",
                 loc="left", color=TEXT, fontsize=11)
    ax.legend(ncol=4, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.14))
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "model_ladder.png"), dpi=150)
    plt.close(fig)


def fig_losses(rows):
    sel = [r for r in rows if r["regions"] == "noZI" and r["split"] == "buffered"
           and r["train_frac"] == 1.0 and r["name"] == "U-Net (scratch)"]
    if len(sel) < 2:
        return
    sel.sort(key=lambda r: r["macro_f1"])
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(sel) + 1.6))
    y = np.arange(len(sel))
    for i, c in enumerate(C.CLASS_NAMES + ["macro"]):
        key = "macro_f1" if c == "macro" else f"f1_{c}"
        vals = [r[key] for r in sel]
        if c == "macro":
            ax.scatter(vals, y, marker="D", s=70, color=TEXT, label="macro F1", zorder=3)
        else:
            ax.scatter(vals, y, s=60, color=CLASS_COLORS[c], label=c, zorder=3,
                       edgecolor="white", linewidth=1.5)
    for yi, r in zip(y, sel):
        ax.text(r["macro_f1"], yi + 0.28, f"{r['macro_f1']:.3f}", ha="center", fontsize=8,
                color=TEXT)
    ax.set_yticks(y, [r["loss"] for r in sel])
    ax.set_xlabel("test F1")
    ax.set_title("U-Net loss functions: per-class test F1", loc="left", color=TEXT, fontsize=11)
    ax.legend(ncol=5, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.18))
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "loss_comparison.png"), dpi=150)
    plt.close(fig)


def fig_scaling(runs):
    sel = [r for r in runs if r["regions"] == "noZI" and r["split"] == "buffered"]
    curves = defaultdict(list)
    for r in sel:
        curves[(r["name"], r["loss"])].append(r)
    curves = {k: v for k, v in curves.items() if len({r["train_frac"] for r in v}) >= 3}
    if not curves:
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, ((name, loss), rs) in enumerate(sorted(curves.items())):
        g = group(rs, ("train_slices",))
        xs = sorted(k[0] for k in g)
        ms = [mean_std(g[(x,)], lambda r: r["test"]["macro_f1"]) for x in xs]
        m = np.array([a for a, _ in ms]); sd = np.array([b for _, b in ms])
        col = SERIES[i % len(SERIES)]
        ax.plot(xs, m, "-o", color=col, lw=2, ms=6, mec="white", mew=1.5,
                label=f"{name}" + (f" [{loss}]" if loss != "-" else ""))
        if sd.any():
            ax.fill_between(xs, m - sd, m + sd, color=col, alpha=0.15, lw=0)
        ax.text(xs[-1] * 1.08, m[-1], name, color=TEXT, fontsize=9, va="center")
    ax.set_xscale("log")
    ax.set_ylim(0.5, 1.0)  # fixed scale so small wobbles don't read as trends
    ax.set_xlabel("labeled training slices (log scale, 3 regions)")
    ax.set_ylabel("test macro F1")
    ax.set_title("Data scaling: test macro F1 vs. number of labeled slices",
                 loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.6, which="both")
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi * 1.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "data_scaling.png"), dpi=150)
    plt.close(fig)


def fig_overlays(runs):
    """Image / ground truth / prediction / error map for the best noZI test run."""
    sel = [r for r in runs if r["regions"] == "noZI" and r["split"] == "buffered"
           and r["train_frac"] == 1.0
           and os.path.exists(os.path.join(C.RUNS_DIR, r["tag"], "test_pred.npy"))]
    if not sel:
        return
    best = max(sel, key=lambda r: r["test"]["macro_f1"])
    worst = min(sel, key=lambda r: r["test"]["macro_f1"])
    imgs, labs, meta = load_split("test", "buffered", regions="noZI")
    cmap = ListedColormap([CLASS_COLORS[c] for c in C.CLASS_NAMES])
    regions = C.REGION_SETS["noZI"]
    picks = []
    for reg in regions:
        idx = [i for i, (rg, _) in enumerate(meta) if rg == reg]
        picks.append(idx[len(idx) // 2])

    def show_lab(ax, img, lab):
        ax.imshow(img, cmap="gray")
        m = np.ma.masked_where(lab == 0, lab)
        ax.imshow(m, cmap=cmap, vmin=0, vmax=3, alpha=0.55, interpolation="nearest")

    preds = {r["tag"]: np.load(os.path.join(C.RUNS_DIR, r["tag"], "test_pred.npy"))
             for r in {best["tag"]: best, worst["tag"]: worst}.values()}
    cols = [("image", None), ("ground truth", None),
            (f"{worst['name']}", worst), (f"{best['name']}", best),
            (f"errors: {best['name']}", "err")]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(3.2 * len(cols), 3.3 * len(picks)))
    for i, k in enumerate(picks):
        img, lab = imgs[k], labs[k]
        for j, (title, what) in enumerate(cols):
            ax = axes[i, j]
            if j == 0:
                ax.imshow(img, cmap="gray")
            elif j == 1:
                show_lab(ax, img, lab)
            elif what == "err":
                p = preds[best["tag"]][k]
                ax.imshow(img, cmap="gray")
                err = np.ma.masked_where(p == lab, np.ones_like(lab))
                ax.imshow(err, cmap=ListedColormap(["#ec4647"]), alpha=0.7,
                          interpolation="nearest")
                acc = (p == lab).mean()
                ax.text(4, 250, f"{100*(1-acc):.1f}% px wrong", color="white", fontsize=8,
                        bbox=dict(facecolor="black", alpha=0.6, lw=0))
            else:
                show_lab(ax, img, preds[what["tag"]][k])
            if i == 0:
                ax.set_title(title, fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel(f"{meta[k][0]}  z={meta[k][1]}", fontsize=9, color=TEXT2)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c]) for c in C.CLASS_NAMES[1:]]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#ec4647"))
    fig.legend(handles, C.CLASS_NAMES[1:] + ["misclassified"], ncol=4, frameon=False,
               loc="lower center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(OUT, "error_overlays.png"), dpi=130)
    plt.close(fig)


def fig_confusion(runs):
    sel = [r for r in runs if r["regions"] == "noZI" and r["split"] == "buffered"
           and r["train_frac"] == 1.0]
    if not sel:
        return
    best = max(sel, key=lambda r: r["test"]["macro_f1"])
    cm = np.array(best["test"]["confusion"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if cmn[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(4), C.CLASS_NAMES, fontsize=9)
    ax.set_yticks(range(4), C.CLASS_NAMES, fontsize=9)
    ax.set_xlabel("predicted"); ax.set_ylabel("true (row-normalized)")
    ax.set_title(f"Confusion, {best['name']} [{best['loss']}]", fontsize=10, color=TEXT,
                 loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusion_best.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = load_runs()
    if not runs:
        print("no runs found")
        return
    rows = summary_table(runs)
    write_tables(rows)
    fig_ladder(rows)
    fig_losses(rows)
    fig_scaling(runs)
    fig_overlays(runs)
    fig_confusion(runs)
    print(f"\nreport written to {OUT}/")


if __name__ == "__main__":
    main()
