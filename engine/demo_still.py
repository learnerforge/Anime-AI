"""Still image -> depth -> depth plates -> 2.5D shot.

The smallest end-to-end proof of the core bet in project/10_WORLD_3D.md:
one keyframe plus a monocular depth map is enough to produce a moving, fogged,
graded shot. No paid model, no cloud, no PyTorch.

    python engine/demo_still.py --image key.png --out E:/am/work/demo1

Every number it prints is measured.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

if __package__ in (None, ""):  # direct script execution
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from anime_mind.image_ops import fit, load_bgr, parse_size
from anime_mind.layers import save_layers, split_layers
from anime_mind.onnx_depth import DepthEstimator
from anime_mind.parallax import CameraKey, PlateRenderer, required_margin
from anime_mind.render import compose_frame, render_shot, write_json


def colourise_depth(disp: np.ndarray) -> np.ndarray:
    """disp: 1 near .. 0 far -> BGR turbo map."""
    img = ((1.0 - np.clip(disp, 0, 1)) * 255).astype(np.uint8)
    return cv2.applyColorMap(img, cv2.COLORMAP_TURBO)


def camera_path(kind: str, width: int) -> list[CameraKey]:
    w = float(width)
    if kind == "dolly":          # lateral truck, the classic anime establishing move
        return [
            CameraKey(t=0.0, pan_x=-0.014 * w, pan_y=0.002 * w, zoom=0.000),
            CameraKey(t=0.5, pan_x=0.000, pan_y=0.000, zoom=0.016),
            CameraKey(t=1.0, pan_x=0.014 * w, pan_y=-0.002 * w, zoom=0.030),
        ]
    if kind == "push":           # slow push-in, for a reaction shot
        return [
            CameraKey(t=0.0, pan_x=0.0, pan_y=0.0, zoom=0.000),
            CameraKey(t=1.0, pan_x=0.0, pan_y=0.004 * w, zoom=0.085),
        ]
    if kind == "drift":          # almost static, breathing frame
        return [
            CameraKey(t=0.0, pan_x=-0.005 * w, pan_y=0.0, zoom=0.008),
            CameraKey(t=0.5, pan_x=0.004 * w, pan_y=0.002 * w, zoom=0.016),
            CameraKey(t=1.0, pan_x=-0.003 * w, pan_y=-0.002 * w, zoom=0.010),
        ]
    if kind == "tilt":           # crane up, for sky reveals
        return [
            CameraKey(t=0.0, pan_x=0.0, pan_y=0.012 * w, zoom=0.008),
            CameraKey(t=1.0, pan_x=0.002 * w, pan_y=-0.018 * w, zoom=0.026),
        ]
    raise SystemExit(f"unknown camera path: {kind}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="1280x720", help="WIDTHxHEIGHT of the delivery frame")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--camera", default="dolly", choices=["dolly", "push", "drift", "tilt"])
    ap.add_argument("--fog", type=float, default=0.02)
    ap.add_argument("--dust", type=float, default=0.25)
    ap.add_argument("--grain", type=float, default=0.022)
    ap.add_argument("--model", default=None)
    ap.add_argument("--cpu", action="store_true", help="force the CPU execution provider")
    ap.add_argument("--no-encode", action="store_true", help="plates + preview only")
    ap.add_argument("--crf", type=int, default=16)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    size = parse_size(a.size)
    metrics: dict = {"image": os.path.abspath(a.image), "out": os.path.abspath(a.out)}

    key = fit(load_bgr(a.image), size, mode="cover")
    h, w = key.shape[:2]
    metrics["frame"] = [w, h]
    cv2.imwrite(os.path.join(a.out, "key.png"), key)

    # --- depth -------------------------------------------------------------
    t0 = time.time()
    providers = ["CPUExecutionProvider"] if a.cpu else None
    est = DepthEstimator(a.model, providers=providers) if a.model else DepthEstimator(providers=providers)
    t1 = time.time()
    res = est.infer(key)
    t2 = time.time()
    metrics["depth"] = {
        "providers": est.session.get_providers(),
        "load_s": round(t1 - t0, 3),
        "infer_s": round(t2 - t1, 3),
        "net_input_hw": list(res.input_hw),
    }
    cv2.imwrite(os.path.join(a.out, "depth.png"), colourise_depth(res.disp))
    cv2.imwrite(os.path.join(a.out, "depth_sbs.png"),
                np.hstack([key, colourise_depth(res.disp)]))

    # --- plates ------------------------------------------------------------
    t3 = time.time()
    rgb = cv2.cvtColor(key, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    plates = split_layers(rgb, res.disp, n=a.layers)
    t4 = time.time()
    metrics["split_s"] = round(t4 - t3, 3)
    metrics["plates"] = [{"name": l.name, "order": l.order,
                          "nearness": round(l.nearness, 4),
                          "coverage": round(float(l.alpha.mean()), 4)} for l in plates]
    save_layers(plates, os.path.join(a.out, "plates"))

    # --- preview at the midpoint -------------------------------------------
    keys = camera_path(a.camera, w)
    t5 = time.time()
    prev_r = PlateRenderer(plates, required_margin(keys, (h, w)))
    mid = compose_frame(prev_r, keys[len(keys) // 2], 0.5, fog=a.fog, dust=a.dust, grain=a.grain)
    metrics["preview_s"] = round(time.time() - t5, 3)
    cv2.imwrite(os.path.join(a.out, "composite_mid.png"),
                cv2.cvtColor((mid * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))

    # --- shot --------------------------------------------------------------
    if not a.no_encode:
        stats = render_shot(plates, keys, os.path.join(a.out, "shot.mp4"),
                            duration=a.seconds, out_fps=a.fps, twos=True,
                            fog=a.fog, dust=a.dust, grain=a.grain, crf=a.crf)
        metrics["render"] = stats

    write_json(os.path.join(a.out, "metrics.json"), metrics)
    import json
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
