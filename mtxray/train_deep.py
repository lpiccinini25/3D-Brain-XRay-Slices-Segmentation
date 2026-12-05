"""Train a CNN / U-Net on 2D slices.

python -m mtxray.train_deep --arch unet --loss ce
python -m mtxray.train_deep --arch unet --loss ce_dice --train-frac 0.25
python -m mtxray.train_deep --arch cnn
python -m mtxray.train_deep --arch smp_unet --encoder resnet34   # ImageNet-pretrained encoder

Training runs for a fixed number of optimizer *steps* (not epochs), so runs
with fewer training slices (--train-frac) get the same compute budget.
The whole dataset is tiny (a few hundred 256x256 slices), so it is kept on
the device as one tensor and augmented on the fly with flips / 90-degree
rotations / mild intensity jitter; no DataLoader needed.
The checkpoint with the best validation macro F1 is evaluated on test.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .data import load_split, normalize_slices
from .metrics import confusion, format_scores, save_scores, scores
from .unet import SimpleCNN, UNet, dice_loss, focal_loss


def to_tensors(split, a, device, train_frac=1.0):
    imgs, labs, _ = load_split(split, a.split, regions=a.regions, train_frac=train_frac)
    x = torch.from_numpy(normalize_slices(imgs)).unsqueeze(1).to(device)
    y = torch.from_numpy(labs.astype(np.int64)).to(device)
    return x, y


def augment(x, y):
    if torch.rand(1) < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if torch.rand(1) < 0.5:
        x, y = x.flip(-2), y.flip(-2)
    k = int(torch.randint(0, 4, (1,)))
    x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    gain = 1 + 0.1 * torch.randn(x.shape[0], 1, 1, 1, device=x.device)
    bias = 0.1 * torch.randn(x.shape[0], 1, 1, 1, device=x.device)
    return x * gain + bias, y


def class_weights(y):
    counts = torch.bincount(y.flatten(), minlength=C.NUM_CLASSES).float()
    w = counts.sum() / (C.NUM_CLASSES * counts.clamp(min=1))
    return w / w.mean()


def make_loss(name, weights):
    if name == "ce":
        return lambda lo, t: F.cross_entropy(lo, t)
    if name == "wce":
        return lambda lo, t: F.cross_entropy(lo, t, weight=weights)
    if name == "dice":
        return dice_loss
    if name == "ce_dice":
        return lambda lo, t: F.cross_entropy(lo, t) + dice_loss(lo, t)
    if name == "focal":
        return lambda lo, t: focal_loss(lo, t)
    raise ValueError(name)


def build_model(a):
    if a.arch == "unet":
        return UNet(base=a.base)
    if a.arch == "cnn":
        return SimpleCNN()
    if a.arch == "smp_unet":
        import segmentation_models_pytorch as smp
        return smp.Unet(a.encoder, encoder_weights="imagenet", in_channels=1,
                        classes=C.NUM_CLASSES)
    raise ValueError(a.arch)


@torch.no_grad()
def evaluate(model, x, y, batch=16):
    model.eval()
    cm = np.zeros((C.NUM_CLASSES, C.NUM_CLASSES), np.int64)
    preds = []
    for i in range(0, len(x), batch):
        p = model(x[i:i + batch]).argmax(1)
        cm += confusion(y[i:i + batch].cpu().numpy(), p.cpu().numpy())
        preds.append(p.cpu().numpy().astype(np.uint8))
    return scores(cm), np.concatenate(preds)


def run_tag(a):
    arch = a.arch if a.arch != "smp_unet" else f"smp_unet-{a.encoder}"
    return f"{arch}_{a.loss}_{a.regions}_{a.split}_frac{a.train_frac}_s{a.seed}"


def main(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: CUDA not available, training on CPU will be slow.")
    torch.backends.cudnn.benchmark = True
    out = os.path.join(C.RUNS_DIR, run_tag(a))
    os.makedirs(out, exist_ok=True)

    xtr, ytr = to_tensors("train", a, device, a.train_frac)
    xva, yva = to_tensors("val", a, device)
    print(f"train {tuple(xtr.shape)}  val {tuple(xva.shape)}  device {device}")

    model = build_model(a).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{run_tag(a)}: {n_params/1e6:.2f}M params")
    loss_fn = make_loss(a.loss, class_weights(ytr))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best, history, t0 = -1.0, [], time.time()
    ckpt = os.path.join(out, "best.pt")
    batch = min(a.batch, len(xtr))
    running, n_run = 0.0, 0
    for step in range(1, a.steps + 1):
        model.train()
        idx = torch.randint(0, len(xtr), (batch,), device=device)
        xb, yb = augment(xtr[idx], ytr[idx])
        with torch.autocast(device_type=device, enabled=use_amp):
            loss = loss_fn(model(xb).float(), yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        running += loss.item()
        n_run += 1
        if step % a.eval_every == 0 or step == a.steps:
            s_val, _ = evaluate(model, xva, yva)
            history.append({"step": step, "loss": running / n_run,
                            "val_macro_f1": s_val["macro_f1"], "val_miou": s_val["mean_iou"]})
            flag = ""
            if s_val["macro_f1"] > best:
                best = s_val["macro_f1"]
                torch.save(model.state_dict(), ckpt)
                flag = " *"
            print(f"step {step:5d} loss {running/n_run:.4f} "
                  f"val mF1 {s_val['macro_f1']:.4f} mIoU {s_val['mean_iou']:.4f}{flag}",
                  flush=True)
            running, n_run = 0.0, 0
    train_time = time.time() - t0

    model.load_state_dict(torch.load(ckpt, map_location=device))
    results = {"arch": a.arch, "encoder": a.encoder if a.arch == "smp_unet" else None,
               "loss": a.loss, "regions": a.regions, "split": a.split,
               "train_frac": a.train_frac, "train_slices": len(xtr), "seed": a.seed,
               "params": n_params, "train_time_s": train_time, "history": history,
               "args": vars(a)}
    del xtr, ytr
    for split, (x, y) in (("val", (xva, yva)), ("test", to_tensors("test", a, device))):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        s, preds = evaluate(model, x, y)
        s["infer_time_s"] = time.time() - t
        s["infer_ms_per_slice"] = 1000 * s["infer_time_s"] / len(x)
        results[split] = s
        print(f"[{split}] {format_scores(s)}")
        np.save(os.path.join(out, f"{split}_pred.npy"), preds)
    save_scores(os.path.join(out, "results.json"), results)
    print(f"saved to {out}/")


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["unet", "cnn", "smp_unet"], default="unet")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--loss", choices=["ce", "wce", "dice", "ce_dice", "focal"], default="ce")
    p.add_argument("--regions", default=C.DEFAULT_REGION_SET, choices=list(C.REGION_SETS))
    p.add_argument("--split", default=C.DEFAULT_SPLIT, choices=list(C.SPLITS))
    p.add_argument("--train-frac", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    return p


if __name__ == "__main__":
    main(parser().parse_args())
