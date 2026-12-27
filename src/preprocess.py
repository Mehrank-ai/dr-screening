"""
Fundus image preprocessing, shared by Kaggle training AND the local web app.

Pipeline (same order everywhere):
    1. find the retina (pixels brighter than the black background)
    2. crop to the retina's bounding box
    3. pad to a square (keeps the aspect ratio, so the retina is never squashed)
    4. resize to SIZE x SIZE
    5. CLAHE on luminance  -> local contrast
    6. Ben Graham          -> removes uneven lighting, boosts small lesions
    7. black out everything outside the retina

Steps 1-4 are pure geometry. `geometry()` returns them so lesion masks
(IDRiD) can be transformed EXACTLY like their image (see `apply_geometry`).

Two outputs per image:
    model_img   : fully enhanced, what the network sees
    display_img : steps 1-4 only, the natural-looking photo used to show
                  Grad-CAM overlays to the user
"""
from __future__ import annotations

import cv2
import numpy as np

SIZE = 512


# ---------------------------------------------------------------- geometry
def retina_mask(img_rgb: np.ndarray, tol: int = 10) -> np.ndarray:
    """Boolean mask of the retina (non-black area)."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray > tol).astype(np.uint8)
    # remove specks/text in the black border
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask.astype(bool)


def geometry(img_rgb: np.ndarray, tol: int = 10) -> dict:
    """Compute the crop box + square padding for this image."""
    h, w = img_rgb.shape[:2]
    m = retina_mask(img_rgb, tol)
    if m.sum() < 0.05 * h * w:          # nearly black / weird image: keep whole frame
        y0, x0, y1, x1 = 0, 0, h, w
    else:
        ys, xs = np.where(m)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
    ch, cw = y1 - y0, x1 - x0
    side = max(ch, cw)
    pad_top = (side - ch) // 2
    pad_left = (side - cw) // 2
    return dict(box=(y0, x0, y1, x1), side=side, pad=(pad_top, pad_left))


def apply_geometry(arr: np.ndarray, geo: dict, size: int = SIZE,
                   is_mask: bool = False) -> np.ndarray:
    """Crop + pad + resize an image OR a mask with a precomputed geometry."""
    y0, x0, y1, x1 = geo["box"]
    crop = arr[y0:y1, x0:x1]
    side = geo["side"]
    pt, pl = geo["pad"]
    shape = (side, side) + crop.shape[2:]
    canvas = np.zeros(shape, dtype=crop.dtype)
    canvas[pt:pt + crop.shape[0], pl:pl + crop.shape[1]] = crop
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(canvas, (size, size), interpolation=interp)


# ---------------------------------------------------------------- enhancement
def apply_clahe(img_rgb: np.ndarray, clip: float = 2.0, grid=(8, 8)) -> np.ndarray:
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def ben_graham(img_rgb: np.ndarray, sigma_frac: float = 1 / 30) -> np.ndarray:
    """img*4 - blur*4 + 128 (Ben Graham, Kaggle DR 2015 winner)."""
    sigma = img_rgb.shape[1] * sigma_frac
    blur = cv2.GaussianBlur(img_rgb, (0, 0), sigma)
    return cv2.addWeighted(img_rgb, 4, blur, -4, 128)


# ---------------------------------------------------------------- public API
def preprocess_array(img_rgb: np.ndarray, size: int = SIZE,
                     use_clahe: bool = True, use_ben: bool = True,
                     return_all: bool = False):
    """RGB uint8 array -> model-ready RGB uint8 array (size x size).

    return_all=True also returns (display_img, geometry) for overlays / masks.
    """
    geo = geometry(img_rgb)
    display = apply_geometry(img_rgb, geo, size)
    # shrink the mask a little so Ben Graham's bright edge ring is removed
    inside = cv2.erode(retina_mask(display).astype(np.uint8),
                       np.ones((7, 7), np.uint8)).astype(bool)

    out = display.copy()
    if use_clahe:
        out = apply_clahe(out)
    if use_ben:
        out = ben_graham(out)
    out[~inside] = 0

    if return_all:
        return out, display, geo
    return out


def load_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_rgb(path, img_rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))


def preprocess_file(path, size: int = SIZE, **kw) -> np.ndarray:
    return preprocess_array(load_rgb(path), size, **kw)
