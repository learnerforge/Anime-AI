"""Real-ESRGAN x4 (anime weights) on ONNX Runtime, tiled for a 6 GB card.

Upscaling happens once per *keyframe*, not per rendered frame: the 2.5D
compositor is cheap, so it is far better to render at delivery resolution than
to upscale 96 frames.

Tiling exists because the full graph at 768x432 -> 3072x1728 needs ~1.4 GB of
activations on top of weights. Each tile is run with ``overlap`` input pixels
of context on its interior sides and only the non-overlapping interior of the
tile output is copied, which removes the seam ring that plain tiling leaves
behind. Real image edges stay at the tile edge (no padding is added).
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_MODEL = r"E:\am\models\realesrgan_anime6b.onnx"


def _session(path: str, providers: list[str] | None = None) -> ort.InferenceSession:
    if providers is None:
        avail = ort.get_available_providers()
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"] \
            if "DmlExecutionProvider" in avail else ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(path, so, providers=providers)


class RealESRGAN:
    def __init__(self, model_path: str | None = None, providers: list[str] | None = None,
                 tile: int = 256, overlap: int = 16, scale: int = 4):
        model_path = model_path or DEFAULT_MODEL
        self.session = _session(model_path, providers)
        self.model_path = model_path
        self.in_name = self.session.get_inputs()[0].name
        self.out_name = self.session.get_outputs()[0].name
        self.tile = tile
        self.overlap = overlap
        self.scale = scale
        self.providers = self.session.get_providers()

    def _run(self, rgb: np.ndarray) -> np.ndarray:
        """rgb: HxWx3 float32 0..1 -> 0..1, scale x."""
        x = rgb.transpose(2, 0, 1)[None].astype(np.float32)
        y = self.session.run([self.out_name], {self.in_name: x})[0]
        return np.clip(y[0].transpose(1, 2, 0), 0.0, 1.0).astype(np.float32)

    def upscale(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        s = self.scale
        if h * w <= self.tile * self.tile:
            return self._run(rgb)
        out = np.empty((h * s, w * s, 3), np.float32)
        step = max(1, self.tile - 2 * self.overlap)
        for y0 in range(0, h, step):
            for x0 in range(0, w, step):
                # [y0, y1) x [x0, x1) is the non-overlapping output partition.
                y1, x1 = min(y0 + step, h), min(x0 + step, w)
                # Centre each tile on its partition with `overlap` input pixels
                # of context on every side that is not a real image edge, then
                # shift back inside the frame so tiles are full size when the
                # image is larger than one tile. Only the partition is copied,
                # so tile-border artifacts never reach the output.
                ty0 = max(0, y0 - self.overlap)
                tx0 = max(0, x0 - self.overlap)
                if h > self.tile:
                    ty0 = min(ty0, h - self.tile)
                if w > self.tile:
                    tx0 = min(tx0, w - self.tile)
                ty1, tx1 = min(h, ty0 + self.tile), min(w, tx0 + self.tile)
                tile = rgb[ty0:ty1, tx0:tx1]
                up = self._run(tile)
                oy0, ox0 = (y0 - ty0) * s, (x0 - tx0) * s
                oy1, ox1 = oy0 + (y1 - y0) * s, ox0 + (x1 - x0) * s
                out[y0 * s:y1 * s, x0 * s:x1 * s] = up[oy0:oy1, ox0:ox1]
        return out


def upscale_to(rgb: np.ndarray, model: RealESRGAN, size: tuple[int, int],
               sharpen: float = 0.0) -> np.ndarray:
    """Upscale by x4, cover-crop to the delivery aspect, then downsample.

    The downsample is what makes it look like clean line art instead of
    upscaler sparkle: supersample, then average back down.
    """
    big = model.upscale(rgb)
    out = cover(big, size)
    if sharpen > 0:
        blur = cv2.GaussianBlur(out, (0, 0), 1.2)
        out = np.clip(out + sharpen * (out - blur), 0.0, 1.0)
    return out.astype(np.float32)


def cover(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Centre-crop to an exact aspect, then resize."""
    w, h = size
    ih, iw = rgb.shape[:2]
    target = w / h
    if iw / ih > target:
        nw = int(round(ih * target))
        x0 = (iw - nw) // 2
        rgb = rgb[:, x0:x0 + nw]
    else:
        nh = int(round(iw / target))
        y0 = (ih - nh) // 2
        rgb = rgb[y0:y0 + nh]
    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=256)
    a = ap.parse_args()
    bgr = cv2.imread(a.image)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    m = RealESRGAN(tile=a.tile)
    t = time.time()
    big = m.upscale(rgb)
    print(f"in {rgb.shape[:2]} -> out {big.shape[:2]}  {time.time() - t:.2f}s  {m.providers}")
    cv2.imwrite(a.out, cv2.cvtColor((big * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
