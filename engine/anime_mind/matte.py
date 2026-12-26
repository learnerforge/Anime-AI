"""Character matte (ISNet-anime) on ONNX Runtime.

This is the fix for the highest-severity defect in the pipeline: a band split by
depth cannot know that a character is one object, so a character crossing a
depth quantile is cut in half and the halves move differently. A matte makes the
subject an explicit layer.

Model: `skytnt/anime-seg` -> `isnetis.onnx`, Apache-2.0, 167.9 MB, 1024x1024
input. On the build machine it runs in **0.2 s** on DirectML, which is cheap
enough to do per key.

Feed it the **unenhanced key**, not the Real-ESRGAN/sharpened delivery frame.
The upscaler's texture sparkle on a detailed city background reads as
foreground: on the rooftop key the same drawing measured 23.6 % coverage from
the plain resize, 50.6 % after Real-ESRGAN, and 72.8 % after sharpening, with
the whole city covered in tinted haze. `Shot.build` therefore keeps a
`matte_key` from `prepare_key` and passes that to ISNet; the mask is inferred
at 1024 px anyway, so no detail is lost.

Input convention, and it is a trap: the reference implementation feeds **BGR**
channels (cv2 order) with mean/std `[0.406, 0.456, 0.485] / [0.225, 0.224,
0.229]`. Those constants are RGB means applied to BGR data. Converting to RGB
first produces a subtly wrong mask, so this module does not convert.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_MODEL = r"E:\am\models\anime-seg\isnetis.onnx"
SIZE = 1024
MEAN = np.array([0.406, 0.456, 0.485], np.float32)
STD = np.array([0.225, 0.224, 0.229], np.float32)


class AnimeMatte:
    def __init__(self, model_path: str | None = None,
                 providers: list[str] | None = None):
        self.model_path = model_path or DEFAULT_MODEL
        if providers is None:
            avail = ort.get_available_providers()
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"] \
                if "DmlExecutionProvider" in avail else ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(self.model_path, so, providers=providers)
        self.in_name = self.session.get_inputs()[0].name
        self.out_name = self.session.get_outputs()[0].name
        self.providers = self.session.get_providers()

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        """Return a float32 HxW alpha in 0..1 at the input's resolution."""
        h, w = bgr.shape[:2]
        x = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        x = x.astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        m = self.session.run([self.out_name], {self.in_name: x})[0]
        m = m[0, 0].astype(np.float32)
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(m, 0.0, 1.0)


def coverage(matte: np.ndarray) -> float:
    return float((matte > 0.5).mean())
