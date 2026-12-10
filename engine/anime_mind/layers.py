"""Split a single image + depth map into depth-ordered RGBA plates.

This is the training-free version of the decomposition described in
project/09_DEPTH_MODEL.md and project/10_WORLD_3D.md. It separates by depth
band, not by semantics, so a character straddling a band edge can be cut in
half. That is a known, measurable limitation; see project/25_BUILD_LOG.md.

Convention used everywhere in this package:
    disp / nearness = 1.0 at the camera plane, 0.0 at infinity
    (Depth Anything emits inverse depth, so it is already in this space)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Layer:
    name: str
    rgb: np.ndarray        # float32 0..1, HxWx3
    alpha: np.ndarray      # float32 0..1, HxW
    nearness: float        # mean relative nearness: 0 = farthest, 1 = camera
    order: int             # 0 = farthest, drawn first


def _soft_mask(cond: np.ndarray, feather: int) -> np.ndarray:
    m = (cond.astype(np.float32) * 255).astype(np.uint8)
    if feather > 1:
        m = cv2.GaussianBlur(m, (feather | 1, feather | 1), 0)
    return m.astype(np.float32) / 255.0


def _fill_holes(rgb: np.ndarray, alpha: np.ndarray, radius: int = 5) -> np.ndarray:
    """Fill where a plate's own alpha is empty, with a *soft* guess.

    Telea inpainting alone produced hard vertical streaks when a thin object
    (a pole, a wire) moved off its own footprint. Blurring the inpainted
    guess before it is used turns the artefact into a shallow depth-of-field
    smear, which reads as intentional. Occluded content is genuinely unknown,
    so every option here is a guess; this one is the least distracting.
    """
    hole = alpha < 0.02
    if hole.mean() < 1e-4:
        return rgb
    h, w = hole.shape
    sw, sh = max(1, w // 2), max(1, h // 2)
    small = cv2.resize((rgb * 255).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA)
    s_hole = cv2.resize((hole * 255).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(small, s_hole, radius, cv2.INPAINT_TELEA)
    filled = cv2.GaussianBlur(filled, (0, 0), max(1.0, min(sw, sh) / 48.0))
    filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)
    out = (rgb * 255).astype(np.uint8)
    out[hole] = filled[hole]
    return out.astype(np.float32) / 255.0


def _edges(nearness: np.ndarray, n: int) -> list[float]:
    """Quantile edges, de-duplicated so no band is empty.

    Percentile clipping in the depth normaliser piles pixels on exactly 0.0
    and 1.0, so raw quantiles collapse and whole bands vanish. De-duplicating
    keeps every returned band non-empty.
    """
    e = list(np.percentile(nearness, np.linspace(0, 100, n + 1)).astype(np.float64))
    out = [e[0]]
    for v in e[1:]:
        if v > out[-1] + 1e-5:
            out.append(v)
    return out


def split_layers(rgb: np.ndarray, nearness: np.ndarray, n: int = 4,
                 feather: int | None = None) -> list[Layer]:
    """Band-split by nearness. Fewer bands than requested is normal for
    flat images (sky, gradients)."""
    if rgb.dtype != np.float32:
        rgb = rgb.astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    if feather is None:
        feather = max(5, (round(min(h, w) / 320) * 2 + 1))
    d = np.clip(nearness.astype(np.float32), 0, 1)

    edges = _edges(d, n)
    k = len(edges) - 1
    layers: list[Layer] = []
    for i in range(k):
        lo, hi = edges[i], edges[i + 1]
        cond = (d >= lo) & (d <= hi) if i == k - 1 else (d >= lo) & (d < hi)
        if cond.sum() < 0.001 * d.size:
            continue
        alpha = _soft_mask(cond, feather)
        layers.append(Layer(
            name="back" if i == 0 else ("near" if i == k - 1 else f"mid{i}"),
            rgb=_fill_holes(rgb, alpha),
            alpha=alpha,
            nearness=float(np.median(d[cond])),
            order=i,            # ascending nearness == farthest drawn first
        ))
    if not layers:  # degenerate depth map: one opaque plate
        return [Layer("plane", rgb, np.ones((h, w), np.float32), 0.5, 0)]

    # The farthest plate doubles as the opaque backplate: full coverage, so the
    # compositor never has to invent pixels per frame.
    back = min(layers, key=lambda l: l.order)
    back.alpha = np.ones((h, w), np.float32)
    layers.sort(key=lambda l: l.order)
    return layers


def save_layers(layers: list[Layer], out_dir: str, prefix: str = "layer") -> list[str]:
    import os
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for l in layers:
        rgba = np.dstack([(l.rgb * 255).astype(np.uint8), (l.alpha * 255).astype(np.uint8)])
        p = os.path.join(out_dir, f"{prefix}_{l.order:02d}_{l.name}.png")
        cv2.imwrite(p, cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        paths.append(p)
    return paths
