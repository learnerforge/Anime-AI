"""A Shot: one generated keyframe, made ready to move.

The whole pipeline for a single drawing lives here so that the single-shot CLI
and the multi-shot scene renderer cannot drift apart. A Shot owns its plates
and its pre-padded renderer; it knows nothing about time, encoding or other
shots.

Cost profile on the build machine (1280x720 delivery, 5-6 semantic plates):
    key -> delivery size      2.6 s   (Real-ESRGAN x4 + cover crop)
    depth                     0.6 s   (1.5 s when the machine is throttled)
    subject matte             0.2 s   (ISNet-anime; skipped if no subject)
    semantic seg              0.6-2.5 s
    regions -> plates         0.9-1.6 s
    composite                 0.1-0.5 s/frame (3 warps per plate + atmosphere)
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .camera import camera_path
from .image_ops import fit, load_bgr
from .layers import Layer, split_layers
from .matte import AnimeMatte
from .onnx_depth import DepthEstimator
from .parallax import CameraKey, PlateRenderer, required_margin
from .plates import split_semantic
from .render import compose_frame
from .semantic import SegFormer, regions as semantic_regions
from .upscale import RealESRGAN, cover


def prepare_key(image: str | np.ndarray, size: tuple[int, int],
                up: RealESRGAN | None = None, sharpen: float = 0.35
                ) -> tuple[np.ndarray, dict, np.ndarray]:
    """Load a key and put it at delivery resolution.

    Returns (key_bgr, info, matte_key_bgr). `matte_key` is the same frame
    without Real-ESRGAN enhancement or sharpening: ISNet-anime mistakes the
    upscaler's texture sparkle and sharpening halos on a detailed background
    for foreground, which turns a 24 % character matte into a 50-73 % haze over
    the whole city. The unenhanced drawing gives the clean matte; the soft mask
    is inferred at 1024px anyway, so no detail is lost.

    Upscaling happens here, once per drawing. Doing it after compositing would
    mean running the network on every rendered frame instead of every key.
    """
    raw = load_bgr(image) if isinstance(image, str) else image
    info: dict = {"from_hw": list(raw.shape[:2])}
    plain = fit(raw, size, mode="cover")
    if up is not None:
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        big = up.upscale(rgb)
        target = cover(big, size)
        if sharpen > 0:
            blur = cv2.GaussianBlur(target, (0, 0), 1.2)
            target = np.clip(target + sharpen * (target - blur), 0.0, 1.0)
        key = cv2.cvtColor((target * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
        info["supersampled_hw"] = list(big.shape[:2])
    else:
        key = plain
    info["to_hw"] = list(key.shape[:2])
    return key, info, plain


class Shot:
    """One key, one camera move."""

    def __init__(self, image: str, size: tuple[int, int] = (1280, 720),
                 seconds: float = 4.0, camera: str = "push", amp: float = 1.0,
                 layers: int = 5, upscale: bool = True, sharpen: float = 0.35,
                 fog: float = 0.02, dust: float = 0.25, grain: float = 0.014,
                 gamma: float = 1.4, tile: int = 256,
                 matte: bool = True, plates: str = "semantic",
                 transition_in=None):
        self.image = image
        self.size = (int(size[0]), int(size[1]))
        self.seconds = float(seconds)
        self.transition_in = transition_in
        self.camera = camera
        self.amp = float(amp)
        self.n_layers = int(layers)
        self.upscale = upscale
        self.sharpen = sharpen
        self.fog = fog
        self.dust = dust
        self.grain = grain
        self.gamma = gamma
        self.tile = tile
        self.matte = bool(matte)
        self.plates_mode = str(plates)
        self.key: np.ndarray | None = None
        self.plates: list[Layer] = []
        self.region_field: np.ndarray | None = None
        self.renderer: PlateRenderer | None = None
        self.keys: list[CameraKey] = []
        self.stats: dict = {"image": str(image), "seconds": self.seconds,
                            "camera": camera, "amp": self.amp,
                            "matte": self.matte, "plates_mode": self.plates_mode,
                            "transition_in": transition_in}

    # ------------------------------------------------------------------ build
    def build(self, depth: DepthEstimator | None = None,
              up: RealESRGAN | None = None,
              matte: AnimeMatte | None = None,
              seg: SegFormer | None = None) -> "Shot":
        """Upscale, estimate depth, matte the subject, split into plates."""
        t0 = time.time()
        if up is None and self.upscale:
            up = RealESRGAN(tile=self.tile)
        self.key, info, matte_key = prepare_key(self.image, self.size, up,
                                                sharpen=self.sharpen)
        info["s"] = round(time.time() - t0, 2)
        info["model"] = None if up is None else up.model_path
        self.stats["key"] = info

        t1 = time.time()
        own_depth = depth is None
        depth = depth or DepthEstimator()
        res = depth.infer(self.key)
        self.stats["depth"] = {"infer_s": round(time.time() - t1, 3),
                               "net_input_hw": list(res.input_hw),
                               "own_session": own_depth}
        self.depth_disp = res.disp
        if own_depth:
            del depth

        subject = None
        if self.matte:
            t3 = time.time()
            own_matte = matte is None
            matte = matte or AnimeMatte()
            subj = matte(matte_key)
            if own_matte:
                del matte
            cov = float((subj > 0.5).mean())
            # A matte that covers nearly nothing or nearly everything carries no
            # layer information; splitting on it would only hurt.
            if 0.015 <= cov <= 0.92:
                subject = subj
            self.stats["matte"] = {"coverage": round(cov, 4),
                                   "used": subject is not None,
                                   "infer_s": round(time.time() - t3, 3)}

        t2 = time.time()
        rgb = cv2.cvtColor(self.key, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        labels = None
        if self.plates_mode == "semantic":
            t4 = time.time()
            own_seg = seg is None
            seg = seg or SegFormer()
            labels = seg(self.key)
            names = seg.labels
            if own_seg:
                del seg
            regs, field = semantic_regions(
                labels, res.disp, names, subject=subject,
                max_regions=self.n_layers)
            self.stats["seg"] = {
                "infer_s": round(time.time() - t4, 3),
                "regions": [{"name": r.name, "nearness": round(r.nearness, 4),
                             "coverage": round(r.coverage, 4),
                             "confidence": round(r.confidence, 3)}
                            for r in regs],
            }
            if len(regs) >= 2:
                self.plates = split_semantic(rgb, regs, field)
                self.region_field = field
            else:
                self.stats["seg"]["fallback"] = "too few regions"
        if not self.plates:
            self.plates = split_layers(rgb, res.disp, n=self.n_layers,
                                       subject=subject)
            self.region_field = res.disp
        h, w = self.key.shape[:2]
        self.keys = camera_path(self.camera, w, self.amp)
        self.renderer = PlateRenderer(self.plates, required_margin(self.keys, (h, w)),
                                      gamma=self.gamma)
        self.stats["split_s"] = round(time.time() - t2, 3)
        self.stats["plates"] = [{"name": l.name, "order": l.order,
                                 "nearness": round(l.nearness, 4),
                                 "coverage": round(float(l.alpha.mean()), 4)}
                                for l in self.plates]
        self.stats["margin_px"] = required_margin(self.keys, (h, w))
        return self

    # ------------------------------------------------------------------ frame
    def frame(self, t: float, index: int = 0) -> np.ndarray:
        """Composite the shot at local time t in 0..1."""
        if self.renderer is None:
            raise RuntimeError("Shot.build() must be called before frame()")
        from .parallax import sample_path
        t = float(np.clip(t, 0.0, 1.0))
        return compose_frame(self.renderer, sample_path(self.keys, t), t,
                             fog=self.fog, dust=self.dust, grain=self.grain,
                             seed=index)
