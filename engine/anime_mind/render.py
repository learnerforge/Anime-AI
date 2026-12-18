"""Compose a 2.5D shot and stream it straight into FFmpeg.

Frames are never written to disk: raw RGB24 goes into the encoder's stdin.
On the build machine that changed an 8 s shot from ~90 s of PNG I/O to a few
seconds of pipe writes.

`encode_frames` is the single encoder for everything -- a single shot, a
multi-shot scene, a dissolve -- because the only thing that varies is which
function produces frame k.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from typing import Callable

import cv2
import numpy as np

from .atmosphere import (bloom_inplace, chroma_edges_inplace, dust_inplace,
                         fog_field_inplace, grade_inplace, scratch)
from .parallax import CameraKey, PlateRenderer, required_margin, sample_path

Producer = Callable[[int], np.ndarray]


def compose_frame(renderer: PlateRenderer, cam: CameraKey, t: float,
                  fog: float = 0.02, dust: float = 0.25, grain: float = 0.022,
                  seed: int = 0, bloom_on: bool = True, ca: bool = True,
                  grade_on: bool = True) -> np.ndarray:
    """Over-composite plates farthest-first, then fog the depth field once.

    `grade_on=False` exists for QC: with every effect off, frame 0 must
    reproduce the key that produced the plates. That identity is the only cheap
    way to catch a resampling bug in the warp, and it is checked by
    tools/selftest.py.
    """
    n_layers = len(renderer.pads_rgb)
    h, w = renderer.h, renderer.w
    acc, _a0, d0 = renderer.warp(0, cam, with_depth=True)
    near = scratch(h, w, 1, slot=3)
    near[..., 0] = d0
    if n_layers > 1:
        inv = scratch(h, w, 3, slot=0)
        tmp = scratch(h, w, 3, slot=1)
        w1 = scratch(h, w, 1, slot=4)
        for i in range(1, n_layers):
            rgb, a, dep = renderer.warp(i, cam, with_depth=True)
            # depth composites with the same "over" operator as colour, so the
            # field is the depth of the *visible* surface: N = a*dep + (1-a)*N
            np.subtract(1.0, a, out=w1[..., 0])
            np.multiply(near[..., 0], w1[..., 0], out=near[..., 0])
            np.multiply(a, dep, out=w1[..., 0])
            np.add(near[..., 0], w1[..., 0], out=near[..., 0])
            # colour: standard over, far to near
            a3 = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
            cv2.subtract(1.0, a3, dst=inv)
            cv2.multiply(acc, inv, dst=acc)
            cv2.multiply(rgb, a3, dst=tmp)
            cv2.add(acc, tmp, dst=acc)
    if fog > 0:
        fog_field_inplace(acc, near[..., 0], fog)
    if dust > 0:
        dust_inplace(acc, t, count=max(1, int(90 * dust / 0.25)), seed=seed)
    if bloom_on:
        bloom_inplace(acc)
    if ca:
        chroma_edges_inplace(acc, 1)
    if not grade_on:
        return acc
    return grade_inplace(acc, t=t, grain=grain, seed=seed)


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH")
    return exe


def encode_frames(producer: Producer, out_path: str, n_frames: int, out_fps: int,
                  size: tuple[int, int], repeat: int = 1, crf: int = 16,
                  preset: str = "medium", encoded: str = "libx264",
                  progress: bool = True, label: str = "frame") -> dict:
    """Pull n_frames from producer() and pipe them to FFmpeg.

    size is (width, height). repeat duplicates each produced frame, which is
    how "on twos" is expressed: 12 unique drawings, 24 fps delivery.
    """
    w, h = size
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(out_fps), "-i", "-",
           "-c:v", encoded, "-preset", preset, "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path]
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for k in range(n_frames):
            frame = producer(k)
            buf = (np.clip(frame, 0, 1) * 255.0 + 0.5).astype(np.uint8).tobytes()
            for _ in range(repeat):
                proc.stdin.write(buf)
            if progress and (k % 24 == 0 or k == n_frames - 1):
                el = time.time() - t0
                print(f"  {label} {k + 1}/{n_frames}  {el:5.1f}s  "
                      f"eta {el / (k + 1) * (n_frames - k - 1):5.1f}s", flush=True)
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {err[-800:]}")

    elapsed = time.time() - t0
    return {
        "out": out_path,
        "size": [w, h],
        "out_fps": out_fps,
        "frames_written": n_frames * repeat,
        "frames_unique": n_frames,
        "render_s": round(elapsed, 2),
        "s_per_frame": round(elapsed / max(n_frames, 1), 3),
        "fps_render": round(n_frames / max(elapsed, 1e-6), 2),
        "crf": crf,
        "encoder": encoded,
    }


def render_shot(layers, keys: list[CameraKey], out_path: str,
                duration: float = 8.0, out_fps: int = 24, twos: bool = False,
                fog: float = 0.02, dust: float = 0.25, grain: float = 0.022,
                gamma: float = 1.4, crf: int = 16, preset: str = "medium",
                encoded: str = "libx264", progress: bool = True) -> dict:
    """Render one shot. Returns measured stats."""
    h, w = layers[0].alpha.shape
    margin = required_margin(keys, (h, w))
    renderer = PlateRenderer(layers, margin, gamma=gamma)
    unique_fps = max(1, out_fps // 2) if twos else out_fps
    n_unique = max(1, int(round(duration * unique_fps)))

    def producer(k: int) -> np.ndarray:
        t = k / max(n_unique - 1, 1)
        return compose_frame(renderer, sample_path(keys, t), t,
                             fog=fog, dust=dust, grain=grain, seed=k)

    stats = encode_frames(producer, out_path, n_unique, out_fps, (w, h),
                          repeat=2 if twos else 1, crf=crf, preset=preset,
                          encoded=encoded, progress=progress)
    stats.update({"margin_px": margin, "render_fps": unique_fps,
                  "realtime_x": round(duration / max(stats["render_s"], 1e-6), 2)})
    return stats


def write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
