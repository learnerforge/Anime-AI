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


def soft_fill(rgb: np.ndarray, alpha: np.ndarray, scale: int = 4,
              radius: int = 3, hole_below: float = 0.02) -> np.ndarray:
    """Fill a plate's own holes with a defocused guess.

    A plate only shows its own pixels, so what sits in its holes is never
    visible *except* through a feathered edge that drifts onto them. The fill
    has to be cheap, because it runs once per plate per key, and *smooth*,
    because a wrong guess shows up as a halo that shimmers at 24 fps.

    Telea at quarter resolution: 115 ms at 720p, and the upscale supplies the
    shallow depth-of-field smear for free. A plain blur or a normalised blur
    both leave either a ghost of the hole's contents or a flat patch, and
    inpainting at full resolution costs 2.5 s per plate.

    `hole_below` is the alpha below which a pixel is rebuilt. The backplate is
    forced opaque, so it has to be rebuilt all the way out to its anti-aliased
    rim -- leaving that rim in place produces a one-pixel ghost of every object
    that moves in front of it.
    """
    hole = alpha < hole_below
    if hole.mean() < 1e-4:
        return rgb
    h, w = alpha.shape
    sw, sh = max(1, w // scale), max(1, h // scale)
    small = cv2.resize((np.clip(rgb, 0, 1) * 255).astype(np.uint8), (sw, sh),
                       interpolation=cv2.INTER_AREA)
    small_hole = cv2.resize((hole * 255).astype(np.uint8), (sw, sh),
                            interpolation=cv2.INTER_NEAREST)
    open_px = (small_hole > 0)
    if open_px.any() and not open_px.all():
        filled = cv2.inpaint(small, small_hole, radius, cv2.INPAINT_TELEA)
    else:
        filled = small
    filled = cv2.GaussianBlur(filled, (0, 0), 1.0)
    big = cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)
    out = rgb.copy()
    out[hole] = big[hole].astype(np.float32) / 255.0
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
        alpha = (_soft_mask(r.mask, feather) if r.soft is None
                 else np.clip(r.soft.astype(np.float32), 0.0, 1.0))
        plates.append(Layer(
            name=r.name,
            rgb=rgb,
            alpha=alpha,
            nearness=float(r.nearness),
            order=i,
            depth=field,
        ))

    # Only the far plate is rebuilt. It is forced opaque, so it has to stand on
    # its own wherever a nearer plate later slides off it; every other plate is
    # drawn over that one and its holes are only ever sampled through its own
    # feathered rim, where the original key is precisely what should show
    # through. That keeps the whole split at ~0.2 s instead of ~3.5 s.
    back = plates[0]
    back.rgb = soft_fill(rgb, back.alpha, hole_below=0.9)
    back.alpha = np.ones((h, w), np.float32)
    return plates


def plate_report(plates: list[Layer]) -> list[dict]:
    return [{"name": p.name, "order": p.order,
             "nearness": round(p.nearness, 4),
             "coverage": round(float(p.alpha.mean()), 4)} for p in plates]
