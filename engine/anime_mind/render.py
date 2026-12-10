"""Compose a 2.5D shot and stream it straight into FFmpeg.

Frames are never written to disk: raw RGB24 goes into the encoder's stdin.
On the build machine that changed an 8 s shot from ~90 s of PNG I/O to a few
seconds of pipe writes.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time

import cv2
import numpy as np

from .atmosphere import (bloom_inplace, chroma_edges_inplace, dust_inplace,
                         fog_inplace, grade_inplace, scratch)
from .parallax import CameraKey, PlateRenderer, required_margin, sample_path


def compose_frame(renderer: PlateRenderer, cam: CameraKey, t: float,
                  fog: float = 0.02, dust: float = 0.25, grain: float = 0.022,
                  seed: int = 0, bloom_on: bool = True, ca: bool = True) -> np.ndarray:
    """Over-composite plates farthest-first. Plate 0 is opaque by construction."""
    n_layers = len(renderer.pads_rgb)
    acc, _ = renderer.warp(0, cam)
    fog_inplace(acc, renderer.layers[0].nearness, fog)
    if n_layers > 1:
        h, w = acc.shape[:2]
        inv = scratch(h, w, 3, slot=0)
        tmp = scratch(h, w, 3, slot=1)
        for i in range(1, n_layers):
            rgb, a = renderer.warp(i, cam)
            fog_inplace(rgb, renderer.layers[i].nearness, fog)
            a3 = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
            cv2.subtract(1.0, a3, dst=inv)
            cv2.multiply(acc, inv, dst=acc)
            cv2.multiply(rgb, a3, dst=tmp)
            cv2.add(acc, tmp, dst=acc)
    if dust > 0:
        dust_inplace(acc, t, count=max(1, int(90 * dust / 0.25)), seed=seed)
    if bloom_on:
        bloom_inplace(acc)
    if ca:
        chroma_edges_inplace(acc, 1)
    return grade_inplace(acc, t=t, grain=grain, seed=seed)


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH")
    return exe


def render_shot(layers, keys: list[CameraKey], out_path: str,
                duration: float = 8.0, out_fps: int = 24, twos: bool = True,
                fog: float = 0.02, dust: float = 0.25, grain: float = 0.022,
                gamma: float = 1.4, crf: int = 16, preset: str = "medium",
                encoded: str = "libx264", progress: bool = True) -> dict:
    """Render a shot to MP4. Returns measured stats."""
    h, w = layers[0].alpha.shape
    margin = required_margin(keys, (h, w))
    renderer = PlateRenderer(layers, margin, gamma=gamma)
    unique_fps = max(1, out_fps // 2) if twos else out_fps
    n_unique = max(1, int(round(duration * unique_fps)))
    per_frame = 2 if twos else 1
    total = n_unique * per_frame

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
        for i in range(n_unique):
            t = i / max(n_unique - 1, 1)
            frame = compose_frame(renderer, sample_path(keys, t), t,
                                  fog=fog, dust=dust, grain=grain, seed=i)
            buf = (np.clip(frame, 0, 1) * 255.0 + 0.5).astype(np.uint8).tobytes()
            for _ in range(per_frame):
                proc.stdin.write(buf)
            if progress and (i % 24 == 0 or i == n_unique - 1):
                el = time.time() - t0
                print(f"  frame {i + 1}/{n_unique}  {el:5.1f}s  "
                      f"eta {el / (i + 1) * (n_unique - i - 1):5.1f}s", flush=True)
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
        "margin_px": margin,
        "render_fps": unique_fps,
        "out_fps": out_fps,
        "frames_written": total,
        "frames_unique": n_unique,
        "render_s": round(elapsed, 2),
        "s_per_frame": round(elapsed / max(n_unique, 1), 3),
        "realtime_x": round(duration / max(elapsed, 1e-6), 2),
        "crf": crf, "encoder": encoded,
    }


def write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
