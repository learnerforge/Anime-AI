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
    depth: np.ndarray | None = None   # per-pixel nearness, valid where alpha > 0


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


def _layer_depth(d: np.ndarray, cond: np.ndarray, feather: int,
                 fallback: float) -> np.ndarray:
    """Per-pixel nearness for one band, extended smoothly over the feather.

    A normalised blur of (d * mask) keeps the depth grade continuous across the
    soft edge. Without it the fog would jump at the boundary between two
    plates -- the visible hairline this exists to remove.
    """
    f = max(3, feather | 1)
    num = cv2.GaussianBlur((d * cond).astype(np.float32), (f, f), 0)
    den = cv2.GaussianBlur(cond.astype(np.float32), (f, f), 0)
    den = np.maximum(den, 1e-3)
    out = num / den
    out[~cond] = fallback
    # blend back toward the smooth field where the mask is thin
    w = np.clip(den * 3.0, 0.0, 1.0)
    return (out * w + fallback * (1.0 - w)).astype(np.float32)


def split_layers(rgb: np.ndarray, nearness: np.ndarray, n: int = 4,
                 feather: int | None = None,
                 subject: np.ndarray | None = None) -> list[Layer]:
    """Split into depth-ordered plates, optionally with an explicit subject.

    Without `subject` this is a pure band split: a character crossing a depth
    quantile is cut in half and the halves move differently. With a matte, the
    subject becomes one rigid plate whose nearness is its own median depth, the
    background is inpainted behind it, and the background bands are computed
    from the background's depth distribution rather than the whole frame.

    `subject` is an alpha in 0..1 at the same size as `rgb`. Near-empty or
    near-full mattes fall back to the band split, because a matte that covers
    nothing, or everything, carries no layer information.
    """
    if rgb.dtype != np.float32:
        rgb = rgb.astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    if feather is None:
        feather = max(5, (round(min(h, w) / 320) * 2 + 1))
    d = np.clip(nearness.astype(np.float32), 0, 1)

    subj = None
    if subject is not None:
        m = np.clip(subject.astype(np.float32), 0.0, 1.0)
        cov = float((m > 0.5).mean())
        if 0.015 <= cov <= 0.92:
            subj = m

    if subj is None:
        return _band_layers(rgb, d, n, feather, bg=None)

    behind = 1.0 - subj
    # Quantiles from the background only: a subject that is close must not
    # pull the band edges toward it and collapse the background's bands.
    visible = d[subj < 0.5]
    if visible.size < 64:
        return _band_layers(rgb, d, n, feather, bg=None)
    bg_layers = _band_layers(rgb, d, n, feather, bg=behind, sample=visible)

    # The subject is one plate at one distance. A full-body figure does not
    # change distance head to toe, and fogging it per pixel looks wrong.
    near_subj = float(np.median(d[subj > 0.5]))
    char = Layer(name="subject", rgb=rgb, alpha=subj, nearness=near_subj,
                 order=0, depth=np.full((h, w), near_subj, np.float32))

    plates = sorted(bg_layers + [char], key=lambda l: l.nearness)
    for i, l in enumerate(plates):
        l.order = i
    # The farthest plate is the backplate. It must be opaque, including behind
    # the subject, so the compositor never invents pixels; the subject draws
    # over it in order.
    plates[0].alpha = np.ones((h, w), np.float32)
    plates[0].depth = d.copy()
    return plates


def _band_layers(rgb: np.ndarray, d: np.ndarray, n: int, feather: int,
                 bg: np.ndarray | None, sample: np.ndarray | None = None) -> list[Layer]:
    h, w = d.shape
    edges = _edges(d if sample is None else sample, n)
    k = len(edges) - 1
    layers: list[Layer] = []
    gate = np.ones((h, w), np.float32) if bg is None else np.clip(bg, 0, 1)
    for i in range(k):
        lo, hi = edges[i], edges[i + 1]
        cond = (d >= lo) & (d <= hi) if i == k - 1 else (d >= lo) & (d < hi)
        if bg is not None:
            cond = cond & (bg > 0.5)
        if cond.sum() < 0.001 * d.size:
            continue
        alpha = _soft_mask(cond, feather)
        if bg is not None:
            # never draw background over the subject
            alpha *= gate
        med = float(np.median(d[cond]))
        layers.append(Layer(
            name="back" if i == 0 else ("near" if i == k - 1 else f"mid{i}"),
            rgb=_fill_holes(rgb, alpha) if bg is None else rgb.copy(),
            alpha=alpha,
            nearness=med,
            order=i,
            depth=_layer_depth(d, cond, feather, med),
        ))
    if not layers:
        return [Layer("plane", rgb, np.ones((h, w), np.float32), 0.5, 0,
                      np.full((h, w), 0.5, np.float32))]
    back = min(layers, key=lambda l: l.order)
    back.alpha = np.ones((h, w), np.float32)
    back.depth = d.copy()
    if bg is not None:
        # one inpainting pass for the whole background plate, not per band
        filled = _fill_holes(back.rgb, gate)
        for l in layers:
            l.rgb = filled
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
