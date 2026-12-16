"""Still image -> depth -> depth plates -> 2.5D shot.

The smallest end-to-end proof of the core bet in project/10_WORLD_3D.md:
one keyframe plus a monocular depth map is enough to produce a moving, fogged,
graded shot. No paid model, no cloud, no PyTorch.

    python engine/demo_still.py --image key.png --out E:/am/work/demo1

For more than one shot, use engine/scene.py instead; this is the single-shot
inspector, and it dumps depth, plates and a midpoint composite so the failure
modes are visible rather than inferred.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

if __package__ in (None, ""):  # direct script execution
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from anime_mind.camera import PRESETS
from anime_mind.image_ops import parse_size
from anime_mind.layers import save_layers
from anime_mind.parallax import PlateRenderer, required_margin
from anime_mind.render import compose_frame, render_shot, write_json
from anime_mind.shot import Shot


def colourise_depth(disp: np.ndarray) -> np.ndarray:
    """disp: 1 near .. 0 far -> BGR turbo map."""
    img = ((1.0 - np.clip(disp, 0, 1)) * 255).astype(np.uint8)
    return cv2.applyColorMap(img, cv2.COLORMAP_TURBO)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="1280x720", help="WIDTHxHEIGHT of the delivery frame")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--camera", default="dolly", choices=list(PRESETS))
    ap.add_argument("--amp", type=float, default=1.0, help="camera move scale")
    ap.add_argument("--fog", type=float, default=0.02)
    ap.add_argument("--dust", type=float, default=0.25)
    ap.add_argument("--grain", type=float, default=0.014)
    ap.add_argument("--model", default=None, help="depth ONNX model path")
    ap.add_argument("--cpu", action="store_true", help="force the CPU execution provider")
    ap.add_argument("--no-encode", action="store_true", help="plates + preview only")
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--upscale", action="store_true",
                    help="Real-ESRGAN x4 the key to delivery size before splitting")
    ap.add_argument("--upscale-model", default=None)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--sharpen", type=float, default=0.35)
    ap.add_argument("--no-matte", action="store_true",
                    help="split by depth bands only; a character will be cut")
    ap.add_argument("--plates", choices=("semantic", "depth"), default="semantic",
                    help="semantic regions (default) or raw depth bands")
    ap.add_argument("--twos", action="store_true",
                    help="render 12 unique fps and duplicate (half the render cost)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    size = parse_size(a.size)
    metrics: dict = {"image": os.path.abspath(a.image), "out": os.path.abspath(a.out)}

    shot = Shot(a.image, size=size, seconds=a.seconds, camera=a.camera, amp=a.amp,
                layers=a.layers, upscale=a.upscale, sharpen=a.sharpen,
                fog=a.fog, dust=a.dust, grain=a.grain, tile=a.tile,
                matte=not a.no_matte, plates=a.plates)
    from anime_mind.matte import AnimeMatte
    from anime_mind.onnx_depth import DepthEstimator
    from anime_mind.semantic import SegFormer
    from anime_mind.upscale import RealESRGAN
    providers = ["CPUExecutionProvider"] if a.cpu else None
    depth = DepthEstimator(a.model, providers=providers) if a.model else DepthEstimator(providers=providers)
    up = None
    if a.upscale:
        up = RealESRGAN(a.upscale_model, tile=a.tile)
    matte = AnimeMatte(providers=providers) if not a.no_matte else None
    seg = SegFormer(providers=providers) if a.plates == "semantic" else None
    shot.build(depth=depth, up=up, matte=matte, seg=seg)

    h, w = shot.key.shape[:2]
    metrics["frame"] = [w, h]
    metrics.update(shot.stats)
    cv2.imwrite(os.path.join(a.out, "key.png"), shot.key)
    cv2.imwrite(os.path.join(a.out, "depth.png"), colourise_depth(shot.depth_disp))
    cv2.imwrite(os.path.join(a.out, "depth_sbs.png"),
                np.hstack([shot.key, colourise_depth(shot.depth_disp)]))
    if shot.region_field is not None:
        cv2.imwrite(os.path.join(a.out, "depth_plates.png"),
                    colourise_depth(shot.region_field))
    save_layers(shot.plates, os.path.join(a.out, "plates"))

    # --- preview at the midpoint -------------------------------------------
    mid = compose_frame(shot.renderer, shot.keys[len(shot.keys) // 2], 0.5,
                        fog=a.fog, dust=a.dust, grain=a.grain)
    cv2.imwrite(os.path.join(a.out, "composite_mid.png"),
                cv2.cvtColor((mid * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))

    # --- shot --------------------------------------------------------------
    if not a.no_encode:
        metrics["render"] = render_shot(
            shot.plates, shot.keys, os.path.join(a.out, "shot.mp4"),
            duration=a.seconds, out_fps=a.fps, twos=a.twos,
            fog=a.fog, dust=a.dust, grain=a.grain, crf=a.crf)

    write_json(os.path.join(a.out, "metrics.json"), metrics)
    print(json.dumps({k: metrics[k] for k in
                      ("frame", "key", "depth", "matte", "seg", "split_s",
                       "plates", "render")
                      if k in metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
