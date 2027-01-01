"""Run the complete, working ANIME-MIND pipeline with one command.

    E:\\am\\.venv\\Scripts\\python.exe engine\\run_all.py

Steps, in order (every step is measured and prints what it did):

1. **Keyframes** — check the four generated keys in ``E:\\am\\work\\gen``
   (``sc_road.png``, ``sc_station.png``, ``sc_classroom.png``,
   ``sc_rooftop.png``). If all are present, generation is skipped (the
   recorded ``keys.json`` is left untouched). Any missing key is generated
   with ``engine/tools/keys.py --sheet engine/examples/keys_example.json``
   (SD1.5 int8 ONNX on DirectML, ~43-68 s per 768x448 key).
2. **Scene** — builds every shot (upscale -> depth -> matte -> semantic
   plates -> parallax -> atmosphere), runs the QC gate on every shot
   (identity, flicker, exposed fill) and encodes the multi-shot MP4 with
   FFmpeg. A QC failure exits non-zero.
3. **Checks** (optional) — ``--tests`` runs the 176-case development matrix
   (``engine/tools/testcases.py --real``) and ``engine/tools/selftest.py``
   before the render.

Options let you point at another work directory, edit list or output file:

    python engine/run_all.py --work E:/am/work --out E:/am/work/scene/scene.mp4
    python engine/run_all.py --tests                # full gate + render
    python engine/run_all.py --force-keys           # regenerate keys first
    python engine/run_all.py --no-encode            # build + QC only
    python engine/run_all.py --no-upscale --no-matte

Outputs (default work dir ``E:\\am\\work``):
    gen\\*.png + gen\\keys.json       generated keyframes and their manifest
    scene\\scene.mp4                 the 19.5 s, 1280x720, 24 fps scene
    scene\\scene_metrics.json         per-shot plates, matte, QC and render stats

The scene edit list is ``engine/examples/scene_example.json``; its image paths
are absolute (``E:/am/work/gen/...``), so with a custom ``--work`` you must
also pass a matching ``--edit``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "engine")
TOOLS = os.path.join(ENGINE, "tools")
PY = sys.executable

DEFAULT_WORK = r"E:\am\work"
DEFAULT_SHEET = os.path.join(ENGINE, "examples", "keys_example.json")
DEFAULT_EDIT = os.path.join(ENGINE, "examples", "scene_example.json")
MODEL_FILES = {
    "depth": r"E:\am\models\depth-anything-v2-small\onnx\model_fp16.onnx",
    "sd15 unet": r"E:\am\models\anything-v5-int8-onnx\unet\model.onnx",
    "sd15 text": r"E:\am\models\anything-v5-int8-onnx\text_encoder\model.onnx",
    "sd15 vae": r"E:\am\models\anything-v5-int8-onnx\vae_decoder\model.onnx",
    "isnet": r"E:\am\models\anime-seg\isnetis.onnx",
    "segformer": r"E:\am\models\segformer-ade-b0\onnx\model_fp16.onnx",
    "esrgan": r"E:\am\models\realesrgan_anime6b.onnx",
}


def run(cmd: list[str], cwd: str = ROOT) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, cwd=cwd)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run the complete ANIME-MIND pipeline: keys -> scene + QC -> MP4")
    ap.add_argument("--work", default=DEFAULT_WORK,
                    help=f"work directory (default {DEFAULT_WORK})")
    ap.add_argument("--sheet", default=DEFAULT_SHEET,
                    help="key sheet JSON (default engine/examples/keys_example.json)")
    ap.add_argument("--edit", default=DEFAULT_EDIT,
                    help="scene edit list JSON (default engine/examples/scene_example.json)")
    ap.add_argument("--out", default=None,
                    help="output MP4 (default <work>/scene/scene.mp4)")
    ap.add_argument("--force-keys", action="store_true",
                    help="regenerate all keys even if they exist")
    ap.add_argument("--crf", type=int, default=None, help="x264 CRF (default 16)")
    ap.add_argument("--no-encode", action="store_true",
                    help="build shots and run QC only; do not encode MP4")
    ap.add_argument("--no-upscale", action="store_true",
                    help="skip Real-ESRGAN (raw key size)")
    ap.add_argument("--no-matte", action="store_true",
                    help="skip ISNet subject matte")
    ap.add_argument("--plates", choices=("semantic", "depth"), default=None,
                    help="plate mode override (default from edit list: semantic)")
    ap.add_argument("--qc-samples", type=int, default=24,
                    help="frames sampled per shot for QC (default 24)")
    ap.add_argument("--tests", action="store_true",
                    help="run selftest.py and testcases.py --real before rendering")
    a = ap.parse_args()

    work = os.path.abspath(a.work)
    gen = os.path.join(work, "gen")
    out = a.out or os.path.join(work, "scene", "scene.mp4")
    t0 = time.time()

    print("ANIME-MIND - complete project run")
    print(f"  repo     : {ROOT}")
    print(f"  python   : {sys.version.split()[0]} ({PY})")
    print(f"  work dir : {work}")
    print(f"  scene out: {out}")

    missing = [name for name, p in MODEL_FILES.items() if not os.path.exists(p)]
    if missing:
        print("\nmissing model files:", ", ".join(missing))
        print("download them with engine/tools/download.py (see engine/README.md)")
        return 2
    print(f"  models   : {len(MODEL_FILES)} checked, all present in E:\\am\\models")

    # 1. keys ------------------------------------------------------------
    with open(a.sheet, encoding="utf-8") as f:
        sheet = json.load(f)
    key_files = [e["file"] for e in sheet["keys"]]
    present = [f for f in key_files if os.path.exists(os.path.join(gen, f))]
    missing_keys = [f for f in key_files if f not in present]
    if missing_keys or a.force_keys:
        print(f"\n[1/2] keyframes: generating {len(key_files)} key(s) -> {gen}")
        rc = run([PY, os.path.join(TOOLS, "keys.py"), "--sheet", a.sheet,
                  "--out", gen] + (["--force"] if a.force_keys else []))
        if rc != 0:
            print("key generation failed; stopping")
            return rc
    else:
        print(f"\n[1/2] keyframes: all {len(key_files)} keys present in {gen} - skipped "
              f"(use --force-keys to regenerate)")

    # optional tests ------------------------------------------------------
    if a.tests:
        print("\n[tests] legacy 60-check selftest + 176-case matrix (--real)")
        rc = run([PY, os.path.join(TOOLS, "selftest.py")])
        if rc != 0:
            return rc
        rc = run([PY, os.path.join(TOOLS, "testcases.py"), "--real"])
        if rc != 0:
            return rc

    # 2. scene + QC ---------------------------------------------------------
    print(f"\n[2/2] scene: build shots, QC gate, encode -> {out}")
    cmd = [PY, os.path.join(ENGINE, "scene.py"), "--edit", a.edit, "--out", out, "--qc"]
    if a.crf is not None:
        cmd += ["--crf", str(a.crf)]
    if a.no_encode:
        cmd.append("--no-encode")
    if a.no_upscale:
        cmd.append("--no-upscale")
    if a.no_matte:
        cmd.append("--no-matte")
    if a.plates:
        cmd += ["--plates", a.plates]
    cmd += ["--qc-samples", str(a.qc_samples)]
    rc = run(cmd)
    if rc != 0:
        print(f"\nscene run failed (exit {rc}) - see QC output above")
        return rc

    metrics = os.path.splitext(out)[0] + "_metrics.json"
    summary = {"work": work, "out": out, "metrics": metrics, "seconds": round(time.time() - t0, 1)}
    if os.path.exists(metrics):
        with open(metrics, encoding="utf-8") as f:
            d = json.load(f)
        for k in ("duration_s", "frames_written", "frames_unique", "render_s",
                  "s_per_frame", "fps_render", "realtime_x", "starts", "transitions"):
            if k in d:
                summary[k] = d[k]
        summary["shots"] = [
            {
                "image": os.path.basename(s.get("image", "")),
                "seconds": s.get("seconds"),
                "plates": len(s.get("plates", [])),
                "qc_passed": (s.get("qc") or {}).get("passed"),
            }
            for s in d.get("per_shot", [])
        ]
    print("\ncomplete project run finished")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
