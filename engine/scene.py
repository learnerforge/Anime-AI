"""Render a multi-shot scene from a JSON edit list.

    python engine/scene.py --edit E:/am/work/scene1.json --out E:/am/work/scene1/scene.mp4

The edit list is deliberately plain JSON, because shot length and cutting are
authoring decisions, not model outputs. Per-shot "transition" is the transition
*before* that shot: "cut", {"kind": "dissolve", "seconds": 0.7}, or
{"kind": "dip", "seconds": 1.2}.

    {
      "size": [1280, 720],
      "fps": 24,
      "transition": {"kind": "cut"},
      "dip_colour": [0.045, 0.032, 0.040],
      "layers": 5, "sharpen": 0.35,
      "plates": "semantic",
      "matte": true,
      "fog": 0.02, "dust": 0.25, "grain": 0.014,
      "shots": [
        {"image": "key_a.png", "seconds": 5.0, "camera": "pan_right", "amp": 1.0},
        {"image": "key_b.png", "seconds": 4.0, "camera": "push", "amp": 0.8,
         "transition": {"kind": "dip", "seconds": 1.2}}
      ]
    }

`plates` is "semantic" (separate plates per segmented region, the default) or
"depth" (raw depth bands). `matte` adds the subject as its own plate; both are
per-shot overridable.

Every number it prints is measured.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

if __package__ in (None, ""):  # direct script execution
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anime_mind.matte import AnimeMatte
from anime_mind.onnx_depth import DepthEstimator
from anime_mind.scene import DEFAULT_DIP, layout, render_scene
from anime_mind.qc import measure_shot
from anime_mind.semantic import SegFormer
from anime_mind.shot import Shot
from anime_mind.upscale import RealESRGAN


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edit", required=True, help="JSON edit list")
    ap.add_argument("--out", required=True, help="output MP4")
    ap.add_argument("--crf", type=int, default=None)
    ap.add_argument("--no-upscale", action="store_true")
    ap.add_argument("--no-matte", action="store_true")
    ap.add_argument("--plates", choices=("semantic", "depth"), default=None,
                    help="semantic regions (default) or raw depth bands")
    ap.add_argument("--no-encode", action="store_true")
    ap.add_argument("--qc", action="store_true",
                    help="measure identity, flicker and exposed fill per shot")
    ap.add_argument("--qc-samples", type=int, default=24,
                    help="frames sampled along each shot for --qc (default 24)")
    a = ap.parse_args()

    with open(a.edit, encoding="utf-8") as f:
        spec = json.load(f)
    base = os.path.dirname(os.path.abspath(a.edit))

    def resolve(p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(base, p)

    size = tuple(spec.get("size", [1280, 720]))
    fps = int(spec.get("fps", 24))
    default_transition = spec.get("transition", {"kind": "cut"})
    dip = tuple(spec.get("dip_colour", DEFAULT_DIP))
    do_up = bool(spec.get("upscale", True)) and not a.no_upscale

    depth = DepthEstimator()
    up = RealESRGAN(tile=int(spec.get("tile", 256))) if do_up else None
    if up:
        print(f"upscaler: {os.path.basename(up.model_path)} on {up.providers[0]}",
              flush=True)
    do_matte = bool(spec.get("matte", True)) and not a.no_matte
    matte = AnimeMatte() if do_matte else None
    if matte:
        print(f"matte: {os.path.basename(matte.model_path)} on {matte.providers[0]}",
              flush=True)
    plates_mode = a.plates or spec.get("plates", "semantic")
    seg = SegFormer() if plates_mode == "semantic" else None
    if seg:
        print(f"seg: {os.path.basename(seg.model_path)} on {seg.providers[0]}",
              flush=True)

    shots: list[Shot] = []
    for d in spec["shots"]:
        s = Shot(resolve(d["image"]), size=size,
                 seconds=float(d.get("seconds", 4.0)),
                 camera=d.get("camera", "push"),
                 amp=float(d.get("amp", 1.0)),
                 layers=int(d.get("layers", spec.get("layers", 5))),
                 upscale=do_up,
                 sharpen=float(d.get("sharpen", spec.get("sharpen", 0.35))),
                 fog=float(d.get("fog", spec.get("fog", 0.02))),
                 dust=float(d.get("dust", spec.get("dust", 0.25))),
                 grain=float(d.get("grain", spec.get("grain", 0.014))),
                 tile=int(spec.get("tile", 256)),
                 matte=bool(d.get("matte", do_matte)),
                 plates=str(d.get("plates", plates_mode)),
                 transition_in=d.get("transition"))
        t = time.time()
        s.build(depth=depth, up=up, matte=matte, seg=seg)
        m = s.stats.get("matte") or {}
        segs = (s.stats.get("seg") or {}).get("regions") or []
        print(f"built {os.path.basename(s.image):24} {time.time() - t:5.1f}s  "
              f"{len(s.plates)} plates  {s.stats['depth']['infer_s']:.2f}s depth"
              + (f"  subject {m['coverage'] * 100:.1f}%" if m.get("used")
                 else ("  no subject" if m else ""))
              + (f"  regions [{', '.join(r['name'] for r in segs)}]" if segs else ""),
              flush=True)
        shots.append(s)

    qc_failed = False
    if a.qc:
        for s in shots:
            rep = measure_shot(s, samples=a.qc_samples)
            s.stats["qc"] = rep
            name = os.path.basename(s.image)
            tag = "PASS" if rep["passed"] else "FAIL"
            print(f"qc {name:24} {tag}  identity {rep['identity']['mean']:.5f}  "
                  f"flicker {rep['flicker']['mean']:.4f}/{rep['flicker']['max']:.4f}  "
                  f"exposed {rep['exposed_fill']['max']:.4f}", flush=True)
            if not rep["passed"]:
                qc_failed = True
                for why in rep["failures"]:
                    print(f"    {why}", flush=True)

    plan = layout(shots, default_transition)
    joins = ", ".join(f"{k}:{d:g}s" for k, d in plan["transitions"])
    print(f"scene: {len(shots)} shots, {plan['total']:.2f}s @ {fps}fps "
          f"[{joins}]", flush=True)

    if a.no_encode:
        return 1 if qc_failed else 0

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    stats = render_scene(shots, a.out, fps=fps,
                         default_transition=default_transition, dip_colour=dip,
                         crf=16 if a.crf is None else a.crf)
    print(json.dumps({k: v for k, v in stats.items() if k != "per_shot"}, indent=2))
    return 1 if qc_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
