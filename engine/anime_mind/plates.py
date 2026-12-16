"""Turn semantic regions into RGBA plates.

A plate is a painted layer: one image, one alpha, one distance. The split here
never cuts through a region, which is the whole point -- a character straddling
a depth quantile was the pipeline's worst artefact, and no amount of feathering
fixes a plate boundary that runs through a face.

The far plate doubles as the opaque backplate, exactly as in the band split, so
the compositor never invents pixels per frame.

Convention (same as layers.py): nearness 0 = farthest, 1 = camera plane;
order 0 = farthest, drawn first.
"""
from __future__ import annotations

import cv2
import numpy as np

from .layers import Layer, _soft_mask
from .semantic import Region


def soft_fill(rgb: np.ndarray, alpha: np.ndarray, level: int = 8,
              sigma: float = 8.0, hole_below: float = 0.02) -> np.ndarray:
    """Fill a plate's own holes with a defocused guess.

    A plate only shows its own pixels, so what sits in its holes is never
    visible *except* through a feathered edge that drifts onto them. Telea
    inpainting cost ~2 s per plate at 720p with a large hole; a normalised blur
    of a downscale costs ~10 ms and gives the same shallow depth-of-field smear.

    Normalised, not plain: blurring the image alone smears the *contents* of the
    hole into it, so a backplate whose hole is a character carries a ghost of
    that character and drags it along at background speed. Dividing by the
    blurred mask keeps hole pixels out of their own estimate.

    `hole_below` is the alpha below which a pixel is rebuilt. The backplate is
    forced opaque, so it has to be rebuilt all the way out to its anti-aliased
    rim -- leaving that rim in place produces a one-pixel ghost of every object
    that moves in front of it.
    """
    hole = alpha < hole_below
    if hole.mean() < 1e-4:
        return rgb
    h, w = alpha.shape
    m = (alpha >= hole_below).astype(np.float32)
    sw, sh = max(1, w // level), max(1, h // level)
    small_rgb = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    small_m = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA)
    num = cv2.GaussianBlur(small_rgb * small_m[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(small_m, (0, 0), sigma)
    fill = num / np.maximum(den, 1e-3)[..., None]
    thin = den < 0.02
    if thin.any():
        valid = small_m > 0.5
        mean = (small_rgb[valid].mean(0) if valid.any()
                else small_rgb.mean(axis=(0, 1)))
        fill[thin] = mean
    big = cv2.resize(fill, (w, h), interpolation=cv2.INTER_LINEAR)
    out = rgb.copy()
    out[hole] = big[hole]
    return out


def split_semantic(rgb: np.ndarray, regions: list[Region], field: np.ndarray,
                   feather: int | None = None) -> list[Layer]:
    """One plate per region, ordered by nearness, with `field` shared as depth."""
    if rgb.dtype != np.float32:
        rgb = rgb.astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    if feather is None:
        feather = max(5, (round(min(h, w) / 320) * 2 + 1))
    if not regions:
        return [Layer("plane", rgb, np.ones((h, w), np.float32), 0.5, 0,
                      np.full((h, w), 0.5, np.float32))]

    plates: list[Layer] = []
    for i, r in enumerate(sorted(regions, key=lambda r: r.nearness)):
        alpha = _soft_mask(r.mask, feather)
        plates.append(Layer(
            name=r.name,
            rgb=soft_fill(rgb, alpha),
            alpha=alpha,
            nearness=float(r.nearness),
            order=i,
            depth=field,
        ))

    back = plates[0]
    core = back.alpha
    back.rgb = soft_fill(rgb, core, hole_below=0.9)
    back.alpha = np.ones((h, w), np.float32)
    return plates


def plate_report(plates: list[Layer]) -> list[dict]:
    return [{"name": p.name, "order": p.order,
             "nearness": round(p.nearness, 4),
             "coverage": round(float(p.alpha.mean()), 4)} for p in plates]
