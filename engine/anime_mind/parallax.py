"""Depth-dependent layer motion: the 2.5D camera.

    parallax(d) ~ 1 / d

Plates carry `nearness` in 0..1 (1 = camera plane), so the per-plate motion
weight is simply w = nearness ** gamma. A true background plate has
nearness ~ 0 and therefore does not move at all, which is what a lateral
truck should look like.

Plates are warped into an oversized canvas and the delivery window is cropped
out of it: ~25% more pixels than a bare warp, and it buys clean edges without
the mirror smearing of BORDER_REFLECT on the plate itself.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

cv2.setNumThreads(max(1, (os.cpu_count() or 4)))


@dataclass
class CameraKey:
    t: float             # 0..1 through the shot
    pan_x: float = 0.0   # pixels at render width
    pan_y: float = 0.0
    zoom: float = 0.0    # fractional push-in (0.1 = 10%)
    roll: float = 0.0    # degrees


def sample_path(keys: list[CameraKey], t: float) -> CameraKey:
    """Piecewise smoothstep interpolation between camera keys."""
    if not keys:
        return CameraKey(t=t)
    keys = sorted(keys, key=lambda k: k.t)
    if t <= keys[0].t:
        return keys[0]
    if t >= keys[-1].t:
        return keys[-1]
    for a, b in zip(keys, keys[1:]):
        if a.t <= t <= b.t:
            u = (t - a.t) / max(b.t - a.t, 1e-6)
            u = u * u * (3 - 2 * u)
            return CameraKey(
                t=t,
                pan_x=a.pan_x + (b.pan_x - a.pan_x) * u,
                pan_y=a.pan_y + (b.pan_y - a.pan_y) * u,
                zoom=a.zoom + (b.zoom - a.zoom) * u,
                roll=a.roll + (b.roll - a.roll) * u,
            )
    return keys[-1]


def required_margin(keys: list[CameraKey], hw: tuple[int, int]) -> int:
    """Pixels of overscan needed so the delivery window is always covered."""
    h, w = hw
    if not keys:
        return 4
    px = max(abs(k.pan_x) for k in keys)
    py = max(abs(k.pan_y) for k in keys)
    z = max(abs(k.zoom) for k in keys)
    r = max(abs(k.roll) for k in keys) * np.pi / 180.0
    return int(np.ceil(px + py + 0.5 * z * max(h, w) + 0.5 * r * max(h, w) + 8))


class PlateRenderer:
    """Pre-padded plates, one warp each for colour, alpha and depth."""

    def __init__(self, layers, margin: int, gamma: float = 1.4):
        self.layers = sorted(layers, key=lambda l: l.order)
        self.h, self.w = self.layers[0].alpha.shape
        self.m = margin
        self.gamma = float(gamma)
        self.canvas = (self.w + 2 * self.m, self.h + 2 * self.m)
        self.pads_rgb: list[np.ndarray] = []
        self.pads_a: list[np.ndarray] = []
        self.pads_d: list[np.ndarray] = []
        self.weight: list[float] = []
        for i, l in enumerate(self.layers):
            r = np.ascontiguousarray(l.rgb, dtype=np.float32)
            a = np.ascontiguousarray(np.clip(l.alpha, 0, 1), dtype=np.float32)
            if l.depth is not None:
                dep = np.ascontiguousarray(l.depth, dtype=np.float32)
            else:
                dep = np.full((self.h, self.w), l.nearness, np.float32)
            self.pads_rgb.append(cv2.copyMakeBorder(
                r, self.m, self.m, self.m, self.m, cv2.BORDER_REFLECT_101))
            self.pads_a.append(cv2.copyMakeBorder(
                a, self.m, self.m, self.m, self.m, cv2.BORDER_REFLECT_101))
            self.pads_d.append(cv2.copyMakeBorder(
                dep, self.m, self.m, self.m, self.m, cv2.BORDER_REFLECT_101))
            self.weight.append(float(np.clip(l.nearness, 0, 1) ** self.gamma))
        self.centre = (self.w / 2.0 + self.m, self.h / 2.0 + self.m)

    def matrix(self, i: int, cam: CameraKey) -> np.ndarray:
        """Affine matrix for plate i on the overscan canvas."""
        p = self.weight[i]
        s = 1.0 + cam.zoom * p
        M = cv2.getRotationMatrix2D(self.centre, cam.roll, s)
        M[0, 2] += cam.pan_x * p
        M[1, 2] += cam.pan_y * p
        return M

    def warp_onto_canvas(self, arr: np.ndarray, i: int, cam: CameraKey) -> np.ndarray:
        """Warp a single-channel array through plate i's motion, cropped to frame."""
        padded = cv2.copyMakeBorder(arr, self.m, self.m, self.m, self.m,
                                    cv2.BORDER_REFLECT_101)
        m, h, w = self.m, self.h, self.w
        out = cv2.warpAffine(padded, self.matrix(i, cam), self.canvas,
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
        return np.ascontiguousarray(out[m:m + h, m:m + w])

    def warp(self, i: int, cam: CameraKey, with_depth: bool = False):
        """Warp plate i into the frame. Returns (rgb, alpha[, depth])."""
        M = self.matrix(i, cam)
        m, h, w = self.m, self.h, self.w
        rgb = cv2.warpAffine(self.pads_rgb[i], M, self.canvas, flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
        a = cv2.warpAffine(self.pads_a[i], M, self.canvas, flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)
        out = (np.ascontiguousarray(rgb[m:m + h, m:m + w]),
               np.ascontiguousarray(a[m:m + h, m:m + w]))
        if not with_depth:
            return out
        dep = cv2.warpAffine(self.pads_d[i], M, self.canvas, flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
        return out + (np.ascontiguousarray(dep[m:m + h, m:m + w]),)


def disocclusion_fraction(before: np.ndarray, after: np.ndarray) -> float:
    """Fraction of frame that was opaque and is now empty (a quality metric)."""
    empty = (after < 0.05) & (before > 0.5)
    return float(empty.mean())
