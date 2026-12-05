"""Hand-crafted per-pixel features for the classical baselines.

Every feature is computed on a per-slice z-scored image, so the brightness
drift between slices is removed before the classifier sees anything.
"""
import numpy as np
from scipy import ndimage as ndi

SIGMAS = (1.0, 2.0, 4.0, 8.0)


def _hessian_eigs(img, sigma):
    """Eigenvalues of the Hessian (vesselness/blob cue), sorted l1 <= l2."""
    hxx = ndi.gaussian_filter(img, sigma, order=(0, 2))
    hyy = ndi.gaussian_filter(img, sigma, order=(2, 0))
    hxy = ndi.gaussian_filter(img, sigma, order=(1, 1))
    tmp = np.sqrt((hxx - hyy) ** 2 + 4 * hxy ** 2)
    l1 = 0.5 * (hxx + hyy - tmp)
    l2 = 0.5 * (hxx + hyy + tmp)
    return l1 * sigma ** 2, l2 * sigma ** 2  # scale-normalized


def slice_features(img):
    """img: (H, W) float32, z-scored. Returns (H, W, F) float32."""
    feats = [img]
    names = ["raw"]
    for s in SIGMAS:
        g = ndi.gaussian_filter(img, s)
        gm = ndi.gaussian_gradient_magnitude(img, s)
        log = ndi.gaussian_laplace(img, s) * s ** 2
        mean_sq = ndi.gaussian_filter(img ** 2, s)
        local_std = np.sqrt(np.maximum(mean_sq - g ** 2, 0))
        l1, l2 = _hessian_eigs(img, s)
        feats += [g, gm, log, local_std, l1, l2]
        names += [f"gauss_{s}", f"gradmag_{s}", f"log_{s}", f"std_{s}",
                  f"hess1_{s}", f"hess2_{s}"]
    slice_features.names = names
    return np.stack(feats, axis=-1).astype(np.float32)


def volume_features(imgs_norm):
    """imgs_norm: (N, H, W) float32 -> (N, H, W, F) float32."""
    return np.stack([slice_features(im) for im in imgs_norm])


def feature_names():
    slice_features(np.zeros((16, 16), np.float32))
    return slice_features.names
