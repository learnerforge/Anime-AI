"""Image loading and fitting."""
from __future__ import annotations

import cv2
import numpy as np


def load_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read image: {path}")
    return img


def fit(bgr: np.ndarray, size: tuple[int, int], mode: str = "cover") -> np.ndarray:
    """Fit to an exact (w, h).

    cover: fill the frame, centre-crop the overflow. Best for keys: it keeps
    pixel density and never letterboxes. The crop loses the edges of a portrait
    illustration, so a portrait source -> 16:9 output is a deliberate reframe.
    """
    out_w, out_h = size
    h, w = bgr.shape[:2]
    if mode == "stretch":
        return cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    scale = max(out_w / w, out_h / h) if mode == "cover" else min(out_w / w, out_h / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    r = cv2.resize(bgr, (nw, nh), interpolation=interp)
    x0 = max(0, (nw - out_w) // 2)
    y0 = max(0, (nh - out_h) // 2)
    r = r[y0:y0 + out_h, x0:x0 + out_w]
    if r.shape[1] != out_w or r.shape[0] != out_h:  # safety
        r = cv2.resize(r, (out_w, out_h), interpolation=interp)
    return r


def parse_size(s: str) -> tuple[int, int]:
    try:
        w, h = s.lower().replace(" ", "").split("x")
        return int(w), int(h)
    except Exception:
        raise SystemExit(f"bad --size {s!r}, expected WIDTHxHEIGHT like 1280x720")
