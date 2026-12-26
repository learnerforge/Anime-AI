"""Turn semantic regions into RGBA plates.

A plate is a painted layer: one image, one alpha, one distance. The split here
never cuts through a region, which is the whole point -- a character straddling
a depth quantile was the pipeline's worst artefact, and no amount of feathering
fixes a plate boundary that runs through a face.

The backplate is the key itself with the character rebuilt behind by
`fill_behind` (row interpolation), at nearness 0. It is not the farthest
semantic region: that may be a 2 % sliver of sky, and forcing it opaque put its
colour into every seam between plates. It is not a depth-band layer either.

Convention (same as layers.py): nearness 0 = farthest, 1 = camera plane;
order 0 = farthest, drawn first.
"""
from __future__ import annotations

import numpy as np

from .layers import Layer, _soft_mask
from .semantic import Region


def _row_interp(rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Linearly interpolate each row across its holes; leave known pixels alone.

    Vectorised nearest-known-neighbour lookup, so a 720p frame costs ~10 ms.
    Rows with no known pixel at all (a hole spanning the full width) fall back
    to the nearest row that has one.
    """
    h, w = hole.shape
    known = ~hole
    x = np.arange(w, dtype=np.int32)
    left = np.where(known, x, -1)
    np.maximum.accumulate(left, axis=1, out=left)
    right = np.where(known, x, w)
    right = np.minimum.accumulate(right[:, ::-1], axis=1)[:, ::-1]

    li = np.clip(left, 0, w - 1)
    ri = np.clip(right, 0, w - 1)
    denom = np.maximum(right - left, 1).astype(np.float32)
    t = np.clip((x - left).astype(np.float32) / denom, 0.0, 1.0)[..., None]
    rows = np.arange(h)[:, None]
    a = rgb[rows, li]
    b = rgb[rows, ri]
    out = rgb.copy()
    out[hole] = (a + (b - a) * t)[hole]

    empty = ~known.any(axis=1)
    if empty.any():
        good = np.flatnonzero(~empty)
        for y in np.flatnonzero(empty):
            src = good[np.argmin(np.abs(good - y))] if good.size else 0
            out[y] = out[src]
    return out


def fill_behind(rgb: np.ndarray, alpha: np.ndarray,
                hole_below: float = 0.02) -> np.ndarray:
    """Rebuild what a plate hides, by interpolating each row across the hole.

    Only the backplate needs this: it is forced opaque, so when the character's
    plate slides ~40 px away at the other nearness, whatever this invents is
    what her left edge uncovers.

    Both inpainting methods were tried and both were wrong here, for the same
    reason and visibly: Telea propagates the nearest boundary colour, NS the
    gradient, and across a 250 x 450 hole both converge to a *pale average* of
    her rim-lit outline. The result was a body-shaped blob lighter than the sky
    behind her. A horizon is not a membrane problem -- it is nearly constant in
    y and nearly linear in x -- so interpolating along x is not an
    approximation, it is the correct model. It is also seamless by
    construction: at both hole edges the fill equals the known pixel next to
    it, so no silhouette-shaped contour can survive to be exposed.
    """
    hole = alpha < hole_below
    if hole.mean() < 1e-4:
        return rgb
    return _row_interp(np.clip(rgb, 0.0, 1.0), hole)


def split_semantic(rgb: np.ndarray, regions: list[Region], field: np.ndarray,
                   feather: int | None = None, drop_below: float = 0.02) -> list[Layer]:
    """One plate per region over a static backplate, ordered by nearness.

    The backplate is the key itself with the character rebuilt behind by row
    interpolation, at nearness 0. That matters more than it looks: the region
    masks tile the
    frame but their feathered edges do not, so wherever two of them meet the
    backplate shows through a few pixels wide. If the backplate were the
    farthest *region* -- which may be a 2 % sliver of sky -- every seam would
    leak that region's colour and read as a white splotch. Being the key, a
    seam leaks the exact pixels that belong there, so a still frame is
    pixel-exact and a moving one shows a thin, correct-coloured halo instead.

    The character is the one thing the backplate must not keep: it sits 0.02
    away in parallax from her own plate, and a translucent copy of her dragging
    at background speed is the ugliest artefact this pipeline can produce.

    Regions slower than `drop_below` are not emitted: at the camera speeds used
    here their motion is under a pixel, so they would only duplicate the
    backplate through a second resample.
    """
    if rgb.dtype != np.float32:
        rgb = rgb.astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    if feather is None:
        feather = max(5, (round(min(h, w) / 320) * 2 + 1))
    ones = np.ones((h, w), np.float32)
    if not regions:
        return [Layer("plane", rgb, ones, 0.5, 0, np.full((h, w), 0.5, np.float32))]

    subject = max((r for r in regions if r.soft is not None),
                  key=lambda r: r.coverage, default=None)
    subj_rgb = rgb
    hole = np.zeros((h, w), np.float32)
    base = rgb
    if subject is not None:
        hole = np.clip(subject.soft, 0.0, 1.0)
        # Fill only the solid core (matte >= 0.5). In the soft fringe the
        # original key is already the best background estimate, and keeping it
        # lets the un-premultiply below reproduce the key pixel-for-pixel at
        # rest; filling the fringe put invented colour under a low alpha, the
        # un-premultiply clipped at 0/1 and left 0.58 % of the frame >0.2 off.
        base = fill_behind(rgb, 1.0 - hole, hole_below=0.5)
        # The key is already *premultiplied*: a hair pixel at matte 0.4 is 40 %
        # hair over 60 % sky, not 40 % of a hair colour. Drawing it at alpha 0.4
        # over the backplate mixes the sky in a second time and frosts the hair
        # white. Un-premultiplying against `base` restores the colour that,
        # composited back over `base`, reproduces the key. The alpha floor of
        # 0.05 only bounds amplification of a bad `base` estimate in the
        # faintest tail, where the plate contributes almost nothing.
        #
        # Do not extend this alpha over the guard ring `regions()` leaves clear
        # around her. It fixes the ring at rest (the backplate fill shows there)
        # but it also gives the plate a copy of her outline to carry, and that
        # outline is what you see sliding away from her at 24 fps. A faint halo
        # is the cheaper artefact.
        a = np.maximum(hole, 0.05)[..., None]
        subj_rgb = np.clip((rgb - (1.0 - hole[..., None]) * base) / a, 0.0, 1.0)
    plates: list[Layer] = [Layer("backplate", base, ones, 0.0, 0, field)]

    kept = [r for r in regions if r.nearness >= drop_below] or list(regions)
    for i, r in enumerate(sorted(kept, key=lambda r: r.nearness), start=1):
        alpha = (_soft_mask(r.mask, feather) if r.soft is None
                 else np.clip(r.soft.astype(np.float32), 0.0, 1.0))
        plates.append(Layer(
            name=r.name,
            rgb=subj_rgb if r is subject else rgb,
            alpha=alpha,
            nearness=float(r.nearness),
            order=i,
            depth=field,
        ))
    return plates


def plate_report(plates: list[Layer]) -> list[dict]:
    return [{"name": p.name, "order": p.order,
             "nearness": round(p.nearness, 4),
             "coverage": round(float(p.alpha.mean()), 4)} for p in plates]
