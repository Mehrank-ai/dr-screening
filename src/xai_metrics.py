"""
How well does a heatmap (Grad-CAM) point at real lesions? Shared by Kaggle and the laptop.

Only numpy, scipy and scikit-learn (no torch). All arrays are 2-D and the same size:
    cam     float, any range (normalised here to 0..1)
    lesion  bool,  union of lesion masks (MA, HE, EX, SE; the optic disc is NOT a lesion)
    fundus  bool,  the retina area (outside it is black background and is ignored)

Every score has a "random" value, the score an uninformative heatmap would get,
so the thesis can say how many times better than chance the model looks at lesions.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score

LESION_TYPES = ("MA", "HE", "EX", "SE")   # microaneurysms, haemorrhages, hard / soft exudates


def _norm(cam):
    cam = np.asarray(cam, dtype=np.float64)
    lo, hi = cam.min(), cam.max()
    return (cam - lo) / (hi - lo) if hi > lo else np.zeros_like(cam)


def disk(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return x * x + y * y <= radius * radius


def cam_lesion_scores(cam, lesion, fundus, top_frac=0.10, tol_px=15, auc_stride=4) -> dict:
    """Scores of one heatmap against one lesion mask.

    energy_in      share of the heatmap's total "heat" (inside the retina) that lies on lesions
    area_frac      share of the retina covered by lesions      = energy_in of a flat (random) map
    energy_ratio   energy_in / area_frac                       (> 1: better than random)
    top_precision  of the hottest `top_frac` retina pixels, the share that are lesion   (random = area_frac)
    top_recall     share of lesion pixels that fall in that hottest area               (random = top_frac)
    pointing_hit   1 if the single hottest pixel is within `tol_px` of a lesion
    pointing_rand  chance that a random retina pixel is within `tol_px` of a lesion
    pixel_auc      ROC-AUC of heat as a lesion detector over retina pixels           (random = 0.5)
    """
    cam = _norm(cam)
    lesion = np.asarray(lesion, bool) & np.asarray(fundus, bool)
    fundus = np.asarray(fundus, bool)
    out = {"lesion_px": int(lesion.sum()), "fundus_px": int(fundus.sum())}
    if lesion.sum() == 0 or fundus.sum() == 0:
        return out

    c_f = cam[fundus]
    total = c_f.sum()
    out["area_frac"] = float(lesion.sum() / fundus.sum())
    out["energy_in"] = float(cam[lesion].sum() / total) if total > 0 else float("nan")
    out["energy_ratio"] = out["energy_in"] / out["area_frac"]

    k = max(1, int(round(top_frac * c_f.size)))
    thr = np.partition(c_f, -k)[-k]
    hot = (cam >= thr) & fundus
    out["top_precision"] = float((hot & lesion).sum() / hot.sum())
    out["top_recall"] = float((hot & lesion).sum() / lesion.sum())

    near = binary_dilation(lesion, structure=disk(tol_px)) & fundus
    cam_in = np.where(fundus, cam, -1)
    iy, ix = np.unravel_index(np.argmax(cam_in), cam.shape)
    out["pointing_hit"] = int(near[iy, ix])
    out["pointing_rand"] = float(near.sum() / fundus.sum())

    s = (slice(None, None, auc_stride),) * 2                      # subsample pixels: fast, same AUC
    y, sc = lesion[s][fundus[s]], cam[s][fundus[s]]
    out["pixel_auc"] = float(roc_auc_score(y, sc)) if 0 < y.sum() < y.size else float("nan")
    return out


def summarise(rows) -> dict:
    """Mean of each score over images (pointing_hit becomes the pointing-game accuracy)."""
    import pandas as pd
    d = pd.DataFrame(rows)
    keys = ["energy_in", "area_frac", "energy_ratio", "top_precision", "top_recall",
            "pointing_hit", "pointing_rand", "pixel_auc"]
    return {k: float(d[k].mean()) for k in keys if k in d}


def shuffled_baseline(cams, lesions, fundi, seed=42, **kw) -> dict:
    """Control: score each heatmap against ANOTHER image's lesions (a derangement).
    If the model really looks at lesions, the true pairing must beat this clearly."""
    rng = np.random.default_rng(seed)
    n = len(cams)
    perm = np.arange(n)
    while n > 1 and (perm == np.arange(n)).any():
        perm = rng.permutation(n)
    rows = [cam_lesion_scores(cams[i], lesions[perm[i]], fundi[i] & fundi[perm[i]], **kw) for i in range(n)]
    return summarise([r for r in rows if "energy_in" in r])
