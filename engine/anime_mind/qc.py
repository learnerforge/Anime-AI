"""Shot-level QC: identity, structural flicker, exposed fill.

Three deterministic numbers, measured on the plate stack itself with every
atmosphere pass off, so they gate a shot before any retake is discussed:

    identity       zero camera + effects off must reproduce the generated key.
                   Catches warp offsets, alpha/premultiplication errors and a
                   camera preset that forgot to start at rest.
    flicker        mean absolute difference between consecutive frames of the
                   camera path. Catches popping plates and resample shimmer.
    exposed_fill   fraction of the frame where a nearer plate has moved off the
                   hole that `fill_behind` invented in the backplate. This is
                   the visible disocclusion, not an estimate of it.

No model files are needed to measure a built `Shot`; the selftest exercises
the same functions on a synthetic plate stack.
"""
from __future__ import annotations

import cv2
import numpy as np

from .parallax import CameraKey, sample_path
from .render import compose_frame

#: A shot fails the gate if it crosses any of these.
THRESHOLDS = {
    "identity_mean": 0.005,
    "identity_hot_frac": 0.005,   # fraction of pixels with error > 0.2
    "flicker_mean": 0.010,
    "flicker_max": 0.020,
    "exposed_fill_max": 0.050,
}


def key_rgb(shot) -> np.ndarray:
    """The shot's delivery-resolution key as float32 RGB in 0..1."""
    return cv2.cvtColor(shot.key, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def identity_error(frame: np.ndarray, key: np.ndarray) -> dict:
    """Absolute error between a composed frame and the key it came from."""
    d = np.abs(frame - key)
    hot = (d.max(axis=2) > 0.2) if d.ndim == 3 else (d > 0.2)
    return {
        "mean": round(float(d.mean()), 6),
        "p99": round(float(np.percentile(d, 99)), 5),
        "max": round(float(d.max()), 5),
        "hot_frac": round(float(hot.mean()), 6),
    }


def raw_frame(shot, cam: CameraKey, t: float = 0.0, seed: int = 0) -> np.ndarray:
    """Composite with every atmosphere pass disabled (structural QC only)."""
    return compose_frame(shot.renderer, cam, t, fog=0.0, dust=0.0, grain=0.0,
                         seed=seed, bloom_on=False, ca=False, grade_on=False)


def invented_mask(shot) -> np.ndarray:
    """Where the backplate differs from the key: pixels `fill_behind` invented."""
    key = key_rgb(shot)
    back = shot.plates[0].rgb
    if back.dtype != np.float32:
        back = back.astype(np.float32) / 255.0
    if back.shape[:2] != key.shape[:2]:
        back = cv2.resize(back, (key.shape[1], key.shape[0]))
    # 8-bit input keys differ from float RGB by up to 0.5/255; anything above
    # that is a genuinely invented pixel, not quantisation noise.
    return (np.abs(back - key).max(axis=2) > 4e-3)


def exposed_fill(shot, cam: CameraKey, invented: np.ndarray | None = None) -> float:
    """Fraction of the frame showing invented backplate pixels in the open.

    Warps the invented mask with the backplate's motion, accumulates the
    opaque coverage of every nearer plate, and counts invented pixels that no
    foreground plate covers. That is exactly what the viewer sees where a plate
    moves off its own hole.
    """
    r = shot.renderer
    if len(r.pads_rgb) <= 1:
        return 0.0
    if invented is None:
        invented = invented_mask(shot)
    if not invented.any():
        return 0.0
    hole = r.warp_onto_canvas(invented.astype(np.float32), 0, cam)
    cover = np.zeros_like(hole)
    for i in range(1, len(r.pads_rgb)):
        a = r.warp(i, cam)[1]
        cover = cover + a * (1.0 - cover)
    exposed = (hole > 0.5) & (cover < 0.05)
    return float(exposed.mean())


def measure_shot(shot, samples: int = 24, thresholds: dict | None = None) -> dict:
    """Measure identity, flicker and exposed fill across a built shot.

    `samples` frames are pulled evenly along the shot's local time 0..1. The
    first sample is the rest frame (camera paths start at zero), reused as the
    identity frame.
    """
    n = max(1, int(samples))
    key = key_rgb(shot)
    invented = invented_mask(shot)
    prev = None
    diffs: list[float] = []
    fills: list[float] = []
    identity = None
    for k in range(n):
        t = k / max(n - 1, 1)
        cam = sample_path(shot.keys, t)
        frame = raw_frame(shot, cam, t, seed=k)
        if identity is None:
            identity = identity_error(frame, key)
        fills.append(exposed_fill(shot, cam, invented))
        if prev is not None:
            diffs.append(float(np.abs(frame - prev).mean()))
        prev = frame
    d = np.asarray(diffs, np.float32) if diffs else np.zeros(1, np.float32)
    report = {
        "samples": n,
        "identity": identity or {"mean": 0.0, "p99": 0.0, "max": 0.0, "hot_frac": 0.0},
        "flicker": {
            "mean": round(float(d.mean()), 5),
            "p95": round(float(np.percentile(d, 95)), 5),
            "max": round(float(d.max()), 5),
        },
        "exposed_fill": {
            "mean": round(float(np.mean(fills)), 5),
            "max": round(float(np.max(fills)), 5),
        },
    }
    th = dict(THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    failures = []
    if report["identity"]["mean"] > th["identity_mean"]:
        failures.append("identity mean %.5f > %.5f"
                        % (report["identity"]["mean"], th["identity_mean"]))
    if report["identity"]["hot_frac"] > th["identity_hot_frac"]:
        failures.append("identity hot_frac %.5f > %.5f"
                        % (report["identity"]["hot_frac"], th["identity_hot_frac"]))
    if report["flicker"]["mean"] > th["flicker_mean"]:
        failures.append("flicker mean %.5f > %.5f"
                        % (report["flicker"]["mean"], th["flicker_mean"]))
    if report["flicker"]["max"] > th["flicker_max"]:
        failures.append("flicker max %.5f > %.5f"
                        % (report["flicker"]["max"], th["flicker_max"]))
    if report["exposed_fill"]["max"] > th["exposed_fill_max"]:
        failures.append("exposed_fill max %.5f > %.5f"
                        % (report["exposed_fill"]["max"], th["exposed_fill_max"]))
    report["thresholds"] = th
    report["failures"] = failures
    report["passed"] = not failures
    return report
