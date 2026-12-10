"""Atmosphere and grade, computed from depth rather than prompted.

Everything here is deterministic: same inputs -> same pixels. That matters for
retakes and for regression tests.

The hot functions operate *in place* on a float32 HxWx3 buffer and reuse
module-level scratch buffers. At 1280x720 the naive array-per-expression
version spent ~470 ms/frame in memory traffic alone; this version spends ~60 ms.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

cv2.setNumThreads(max(1, (os.cpu_count() or 4)))

_SCRATCH: dict[tuple[int, int, int, int], np.ndarray] = {}
_VIGNETTE: dict[tuple[int, int, float], np.ndarray] = {}
_NOISE: dict[tuple[int, int], list[np.ndarray]] = {}
_EDGE: dict[tuple[int, int], np.ndarray] = {}
_FLAT: dict[tuple[int, int, tuple], np.ndarray] = {}
_GRADE_MAP: dict[tuple, np.ndarray] = {}


def scratch(h: int, w: int, c: int = 3, slot: int = 0) -> np.ndarray:
    """Reusable float32 buffer. Slots let one call hold several at once."""
    key = (h, w, c, slot)
    b = _SCRATCH.get(key)
    if b is None:
        b = np.empty((h, w, c), np.float32)
        _SCRATCH[key] = b
    return b


def flat(h: int, w: int, color: tuple[float, float, float]) -> np.ndarray:
    """A constant colour plane, cached. Used by the single-pass fog blend."""
    key = (h, w, color)
    f = _FLAT.get(key)
    if f is None:
        f = np.empty((h, w, 3), np.float32)
        f[:] = np.array(color, np.float32)
        _FLAT[key] = f
    return f


# --------------------------------------------------------------------------- fog

def fog_transmission(z: np.ndarray, beta: float, near_m: float = 0.8, far_m: float = 18.0) -> np.ndarray:
    """exp(-beta * d): the Beer-Lambert extinction from project/10_WORLD_3D.md."""
    d = near_m + (far_m - near_m) * np.clip(z, 0, 1)
    return np.exp(-beta * d).astype(np.float32)


def apply_fog(rgb: np.ndarray, z: np.ndarray, beta: float,
              color=(0.80, 0.82, 0.88)) -> np.ndarray:
    """Depth-mapped fog (for a single plate with varying depth)."""
    if beta <= 0:
        return rgb
    T = fog_transmission(z, beta)[..., None]
    return (rgb * T + np.array(color, np.float32)[None, None, :] * (1.0 - T)).astype(np.float32)


def fog_inplace(rgb: np.ndarray, nearness: float, beta: float,
                color=(0.80, 0.82, 0.88), near_m: float = 0.8, far_m: float = 18.0) -> np.ndarray:
    """Per-plate fog: one scalar transmittance, blended in a single SIMD pass."""
    if beta <= 0:
        return rgb
    d = near_m + (far_m - near_m) * (1.0 - float(np.clip(nearness, 0, 1)))
    T = float(np.exp(-beta * d))
    if T > 0.9995:
        return rgb
    h, w = rgb.shape[:2]
    cv2.addWeighted(rgb, T, flat(h, w, color), 1.0 - T, 0.0, dst=rgb)
    return rgb


def fog_field_inplace(rgb: np.ndarray, nearness: np.ndarray, beta: float,
                      color=(0.80, 0.82, 0.88), near_m: float = 0.8,
                      far_m: float = 18.0) -> np.ndarray:
    """Per-pixel aerial perspective from the composited depth field.

    out = C + T*(rgb - C) with T = exp(-beta*d). Applying fog per *plate* used
    one scalar transmittance per layer, so the boundary between two plates was
    a visible hairline; this uses the depth of the visible surface instead, and
    as a bonus a receding field fades with distance inside a single plate.
    """
    if beta <= 0:
        return rgb
    h, w = rgb.shape[:2]
    t1 = scratch(h, w, 1, slot=5)          # d, then T
    np.subtract(1.0, nearness, out=t1[..., 0])
    t1 *= (far_m - near_m)
    t1 += near_m
    t1 *= -beta
    np.exp(t1, out=t1)
    t3 = scratch(h, w, 3, slot=6)
    t3[..., 0] = t1[..., 0]
    t3[..., 1] = t1[..., 0]
    t3[..., 2] = t1[..., 0]
    c3 = flat(h, w, color)
    cv2.subtract(rgb, c3, dst=rgb)
    cv2.multiply(rgb, t3, dst=rgb)
    cv2.add(rgb, c3, dst=rgb)
    return rgb


# ------------------------------------------------------------------------- dust

def dust_inplace(rgb: np.ndarray, t: float, count: int = 90, seed: int = 7,
                 opacity: float = 0.35) -> np.ndarray:
    """Drifting motes. Parallax-free but depth-scaled: the cheap stand-in for
    the particle pass in project/10_WORLD_3D.md."""
    if count <= 0:
        return rgb
    h, w = rgb.shape[:2]
    rng = np.random.default_rng(seed)
    p = rng.random((count, 4)).astype(np.float32)
    xs = ((p[:, 0] + 0.012 * np.sin(2 * np.pi * (p[:, 2] + t * 0.15))) % 1.0) * w
    ys = ((p[:, 1] + 0.010 * t * (0.3 + p[:, 3])) % 1.0) * h
    depth = 0.2 + 0.8 * p[:, 2]
    radius = np.maximum(0.7, 2.6 * (1.0 - depth))
    alpha = opacity * (1.0 - 0.6 * depth) * (0.35 + 0.65 * p[:, 3])
    layer = np.zeros_like(rgb)
    for x, y, r, a in zip(xs, ys, radius, alpha):
        cv2.circle(layer, (int(x), int(y)), int(round(r)), (float(a),) * 3, -1, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (0, 0), 0.9)
    rgb += layer * 0.55
    np.clip(rgb, 0.0, 1.0, out=rgb)
    return rgb


# ------------------------------------------------------------------------ bloom

def bloom_inplace(rgb: np.ndarray, threshold: float = 0.82, strength: float = 0.28,
                  radius: float = 21.0) -> np.ndarray:
    """Glow: threshold and blur at quarter resolution, one upscale, 3 blends."""
    h, w = rgb.shape[:2]
    sw, sh = max(1, w // 4), max(1, h // 4)
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    lum = small @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    thr = min(max(threshold, 1e-3), 0.999)
    mask = np.clip((lum - thr) * (1.0 / (1.0 - thr)), 0, 1)[..., None]
    g = cv2.GaussianBlur(small * mask, (0, 0), max(0.6, radius / 4.0))
    g = cv2.GaussianBlur(g, (0, 0), max(0.4, radius / 8.0))
    g = 1.0 - strength * g                      # (1 - s*glow), done small
    glow = scratch(h, w, 3, slot=2)
    cv2.resize(g, (w, h), dst=glow, interpolation=cv2.INTER_LINEAR)
    cv2.subtract(1.0, rgb, dst=rgb)
    cv2.multiply(rgb, glow, dst=rgb)
    cv2.subtract(1.0, rgb, dst=rgb)
    np.clip(rgb, 0.0, 1.0, out=rgb)
    return rgb


# ------------------------------------------------------------------------ grade

def _vignette(h: int, w: int, strength: float) -> np.ndarray:
    key = (h, w, round(strength, 4))
    v = _VIGNETTE.get(key)
    if v is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        v = np.clip(1.0 - strength * np.clip(r - 0.55, 0, None) ** 1.6, 0, 1)[..., None]
        _VIGNETTE[key] = v.astype(np.float32)
    return v


def _noise_pool(h: int, w: int, n: int = 6) -> list[np.ndarray]:
    pool = _NOISE.get((h, w))
    if pool is None:
        rng = np.random.default_rng(12345)
        pool = [rng.standard_normal((h, w, 1), dtype=np.float32) for _ in range(n)]
        _NOISE[(h, w)] = pool
    return pool


def _grade_map(h: int, w: int, vignette: float, contrast: float) -> np.ndarray:
    """Contrast folded into the vignette plane: one multiply at render time.

    Stored 3-channel so cv2.multiply can use it directly; a (h,w,1) plane would
    force numpy broadcasting, which measured ~5x slower than a SIMD pass.
    """
    key = (h, w, float(vignette), float(contrast))
    m = _GRADE_MAP.get(key)
    if m is None:
        m = np.empty((h, w, 3), np.float32)
        v = _vignette(h, w, vignette) if vignette > 0 else 1.0
        m[:] = v * np.float32(contrast)
        _GRADE_MAP[key] = m
    return m


def grade_inplace(rgb: np.ndarray, t: float = 0.0, warmth: float = 1.06,
                  contrast: float = 1.05, vignette: float = 0.16,
                  grain: float = 0.022, seed: int = 0) -> np.ndarray:
    if warmth != 1.0:
        rgb[..., 0] *= warmth
        rgb[..., 2] *= (2.0 - warmth)
        np.clip(rgb, 0.0, 1.0, out=rgb)
    if contrast != 1.0 or vignette > 0:
        m = _grade_map(rgb.shape[0], rgb.shape[1], vignette, contrast)
        cv2.multiply(rgb, m, dst=rgb)
        b = 0.5 * (1.0 - contrast)
        if b != 0.0:
            rgb += b
    if grain > 0:
        pool = _noise_pool(rgb.shape[0], rgb.shape[1])
        n = pool[(seed + int(t * 1000)) % len(pool)]
        rgb += n * grain
    np.clip(rgb, 0.0, 1.0, out=rgb)
    return rgb


# ------------------------------------------------------------- lens artefacts

def chroma_edges_inplace(rgb: np.ndarray, px: int = 1) -> np.ndarray:
    """Lateral colour fringing, applied only where it exists: the frame edges.

    The naive version rolled two full C channels (~190 ms at 720p). Working on
    two narrow strips costs ~6 ms and looks the same.
    """
    if px <= 0:
        return rgb
    h, w = rgb.shape[:2]
    band = max(2, w // 8)
    edge = _EDGE.get((h, w))
    if edge is None:
        e = np.zeros((h, w), np.float32)
        e[:, :band] = 1.0
        e[:, -band:] = 1.0
        e = cv2.GaussianBlur(e, (0, 0), max(1.0, w / 40))[..., None]
        _EDGE[(h, w)] = edge = e.astype(np.float32)
    for sl in (slice(0, band + px), slice(w - band - px, w)):
        sub = rgb[:, sl]
        shifted = sub.copy()
        shifted[..., 0] = np.roll(sub[..., 0], px, axis=1)
        shifted[..., 2] = np.roll(sub[..., 2], -px, axis=1)
        b = edge[:, sl]
        rgb[:, sl] = sub * (1.0 - b) + shifted * b
    return rgb


# ------------------------------------------------------- non-mutating wrappers

def bloom(rgb: np.ndarray, **kw) -> np.ndarray:
    return bloom_inplace(np.ascontiguousarray(rgb, np.float32).copy(), **kw)


def grade(rgb: np.ndarray, **kw) -> np.ndarray:
    return grade_inplace(np.ascontiguousarray(rgb, np.float32).copy(), **kw)


def add_dust(rgb: np.ndarray, t: float, **kw) -> np.ndarray:
    return dust_inplace(np.ascontiguousarray(rgb, np.float32).copy(), t, **kw)


def chroma_aberration(rgb: np.ndarray, px: int = 1) -> np.ndarray:
    return chroma_edges_inplace(np.ascontiguousarray(rgb, np.float32).copy(), px)
