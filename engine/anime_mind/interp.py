"""RIFE 4.25-lite frame interpolation on ONNX Runtime.

Used to turn 12 unique frames per second into 24, instead of duplicating
frames. Anime is animated on twos, so this is optional by design: duplicated
frames are stylistically defensible, real in-betweens are not always better.
The renderer decides per shot.

RIFE needs both dimensions divisible by 32. Inputs are padded by reflection and
the result is cropped back, which is cheaper and safer than resizing twice.
"""
from __future__ import annotations

import numpy as np

from .upscale import _session

DEFAULT_MODEL = r"E:\am\models\rife_v425lite.onnx"
ALIGN = 32


class RIFE:
    def __init__(self, model_path: str | None = None, providers: list[str] | None = None):
        self.session = _session(model_path or DEFAULT_MODEL, providers)
        names = [i.name for i in self.session.get_inputs()]
        self.a, self.b, self.t = names[0], names[1], names[2]
        self.out = self.session.get_outputs()[0].name
        self.providers = self.session.get_providers()

    def _pad(self, x: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        h, w = x.shape[:2]
        ph = (-h) % ALIGN
        pw = (-w) % ALIGN
        if ph or pw:
            x = np.pad(x, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        return x, (h, w)

    def between(self, a: np.ndarray, b: np.ndarray, t: float = 0.5) -> np.ndarray:
        """a, b: HxWx3 float32 0..1. Returns the frame at time t in (0, 1)."""
        pa, (h, w) = self._pad(a)
        pb, _ = self._pad(b)
        x0 = pa.transpose(2, 0, 1)[None].astype(np.float32)
        x1 = pb.transpose(2, 0, 1)[None].astype(np.float32)
        tt = np.array([[[[t]]]], np.float32)
        y = self.session.run([self.out], {self.a: x0, self.b: x1, self.t: tt})[0]
        return np.clip(y[0].transpose(1, 2, 0)[:h, :w], 0.0, 1.0).astype(np.float32)
