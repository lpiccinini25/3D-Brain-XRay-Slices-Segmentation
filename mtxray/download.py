"""python -m mtxray.download [--regions cortex striatum vp zi] [--force]"""
import argparse

from . import config as C
from .data import download

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--regions", nargs="+", default=list(C.REGIONS), choices=list(C.REGIONS))
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    download(a.regions, force=a.force)
