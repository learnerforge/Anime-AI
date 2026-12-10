"""Depth Anything V2 (ONNX) on DirectML / CPU.

No PyTorch: Windows Smart App Control blocks unsigned native DLLs here, so the
whole runtime is ONNX Runtime, whose DLLs are signed by Microsoft.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_MODEL = r"E:\am\models\depth-anything-v2-small\onnx\model_fp16.onnx"
DEFAULT_CFG = r"E:\am\models\depth-anything-v2-small\preprocessor_config.json"


def _build_session(model_path: str, providers: list[str]) -> ort.InferenceSession:
    """Create a session, degrading graph optimisation until one sticks.

    ORT 1.24's layer-norm fusion emits a graph that references a constant it
    dropped, so ORT_ENABLE_ALL raises at init on the CPU EP. DirectML is happy
    with ALL; CPU needs BASIC. Retry rather than special-case a provider.
    """
    last: Exception | None = None
    for level in (ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
                  ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                  ort.GraphOptimizationLevel.ORT_DISABLE_ALL):
        so = ort.SessionOptions()
        so.graph_optimization_level = level
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            return ort.InferenceSession(model_path, so, providers=providers)
        except Exception as e:  # noqa: BLE001 - ORT raises its own type
            last = e
    raise RuntimeError(f"could not create an ORT session: {last}")


@dataclass
class DepthResult:
    disp: np.ndarray          # inverse depth, 0..1, higher = closer
    z: np.ndarray             # relative depth, 0..1, higher = farther
    input_hw: tuple[int, int]


class DepthEstimator:
    def __init__(self, model_path: str = DEFAULT_MODEL, cfg_path: str = DEFAULT_CFG,
                 providers: list[str] | None = None):
        self.cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}
        if providers is None:
            avail = ort.get_available_providers()
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"] \
                if "DmlExecutionProvider" in avail else ["CPUExecutionProvider"]
        self.session = _build_session(model_path, providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _preprocess(self, bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        h, w = bgr.shape[:2]
        size = int((self.cfg.get("size") or {}).get("height", 518))
        mult = int(self.cfg.get("ensure_multiple_of", 14))
        scale = size / min(h, w)                     # lower-bound, keep aspect
        nh, nw = int(round(h * scale)), int(round(w * scale))
        nh = max(mult, int(round(nh / mult)) * mult)
        nw = max(mult, int(round(nw / mult)) * mult)
        img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array(self.cfg.get("image_mean", [0.485, 0.456, 0.406]), np.float32)
        std = np.array(self.cfg.get("image_std", [0.229, 0.224, 0.225]), np.float32)
        rgb = (rgb - mean) / std
        return rgb.transpose(2, 0, 1)[None], (nh, nw)

    def infer(self, bgr: np.ndarray) -> DepthResult:
        h, w = bgr.shape[:2]
        x, (nh, nw) = self._preprocess(bgr)
        raw = self.session.run([self.output_name], {self.input_name: x})[0]
        raw = raw[0].astype(np.float32)
        raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
        disp = normalize01(raw)
        z = 1.0 - disp
        return DepthResult(disp=disp, z=z, input_hw=(nh, nw))


def normalize01(a: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> np.ndarray:
    p1, p2 = np.percentile(a, [lo, hi])
    if p2 - p1 < 1e-6:
        return np.zeros_like(a, dtype=np.float32)
    return np.clip((a - p1) / (p2 - p1), 0.0, 1.0).astype(np.float32)
