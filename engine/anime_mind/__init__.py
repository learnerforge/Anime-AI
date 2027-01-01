"""ANIME-MIND runtime: depth, 2.5D plates, atmosphere, render.

Deliberately PyTorch-free. Windows Smart App Control on the build machine
blocks unsigned native DLLs, and torch's libs are not signed, so every model
here runs through ONNX Runtime (Microsoft-signed DLLs) on DirectML.
"""

__version__ = "0.1.0"

__all__ = [
    "atmosphere",
    "camera",
    "clip_bpe",
    "identity",
    "image_ops",
    "interp",
    "layers",
    "learned",
    "matte",
    "onnx_depth",
    "parallax",
    "plates",
    "qc",
    "render",
    "scene",
    "sd15",
    "semantic",
    "shot",
    "upscale",
]
