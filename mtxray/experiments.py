"""Run the full deep-learning experiment grid (resumable: finished runs are skipped).

python -m mtxray.experiments            # everything
python -m mtxray.experiments --phase losses

Phases
  losses   : U-Net with ce / wce / dice / ce_dice / focal, plus the dilated CNN
  seeds    : best loss (chosen on VALIDATION macro F1) with 3 seeds; CNN 3 seeds
  pretrain : smp U-Net with ImageNet ResNet-34 encoder, best loss, 3 seeds
  scaling  : best-loss U-Net at train fractions 0.02..0.5, 3 seeds each
  extras   : best config on the exact MTNeuro split, and on all 4 regions (incl. ZI)
"""
import argparse
import json
import os
import subprocess
import sys

from . import config as C
from .train_deep import parser as deep_parser, run_tag

LOSSES = ["ce", "wce", "dice", "ce_dice", "focal"]
SEEDS = [0, 1, 2]
FRACS = [0.02, 0.05, 0.1, 0.25, 0.5]


def results_path(argv):
    a = deep_parser().parse_args(argv)
    return os.path.join(C.RUNS_DIR, run_tag(a), "results.json")


def run(argv):
    path = results_path(argv)
    if os.path.exists(path):
        print(f"skip (done): {os.path.dirname(path)}")
        return json.load(open(path))
    print(f"\n=== train_deep {' '.join(argv)}", flush=True)
    subprocess.run([sys.executable, "-m", "mtxray.train_deep", *argv], check=True)
    return json.load(open(path))


def best_loss():
    scores = {}
    for loss in LOSSES:
        p = results_path(["--arch", "unet", "--loss", loss])
        if os.path.exists(p):
            scores[loss] = json.load(open(p))["val"]["macro_f1"]
    best = max(scores, key=scores.get)
    print(f"val macro F1 by loss: {scores} -> best = {best}")
    return best


def main(phases):
    if "losses" in phases:
        for loss in LOSSES:
            run(["--arch", "unet", "--loss", loss])
        run(["--arch", "cnn", "--loss", "ce"])
    loss = best_loss()
    if "seeds" in phases:
        for s in SEEDS[1:]:
            run(["--arch", "unet", "--loss", loss, "--seed", str(s)])
            run(["--arch", "cnn", "--loss", "ce", "--seed", str(s)])
    if "pretrain" in phases:
        for s in SEEDS:
            run(["--arch", "smp_unet", "--encoder", "resnet34", "--loss", loss,
                 "--lr", "3e-4", "--seed", str(s)])
    if "scaling" in phases:
        for f in FRACS:
            for s in SEEDS:
                run(["--arch", "unet", "--loss", loss, "--train-frac", str(f), "--seed", str(s)])
    if "extras" in phases:
        run(["--arch", "unet", "--loss", loss, "--split", "mtneuro"])
        run(["--arch", "smp_unet", "--encoder", "resnet34", "--loss", loss, "--lr", "3e-4",
             "--split", "mtneuro"])
        run(["--arch", "unet", "--loss", loss, "--regions", "all"])


if __name__ == "__main__":
    all_phases = ["losses", "seeds", "pretrain", "scaling", "extras"]
    p = argparse.ArgumentParser()
    p.add_argument("--phase", nargs="+", default=all_phases, choices=all_phases)
    main(p.parse_args().phase)
