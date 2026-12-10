"""Contact sheet from a video, for actually looking at a shot.

FFmpeg filter strings do not survive this environment's shell (quotes are
stripped, commas re-split), so frames are extracted via argv through
subprocess and tiled in OpenCV. No filter graph, no quoting.

    python engine/tools/sheet.py --video shot.mp4 --out sheet.png
    python engine/tools/sheet.py --video shot.mp4 --out sheet.png --n 12 --cols 4
    python engine/tools/sheet.py --video shot.mp4 --out sheet.png --times 0,4.5,9

Each tile is labelled with its timestamp, because "which frame was that" is
the first question every time.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np


def probe_duration(path: str) -> float:
    exe = shutil.which("ffprobe")
    if not exe:
        return 0.0
    out = subprocess.run(
        [exe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def grab(path: str, t: float, tmp: str, idx: int, width: int) -> np.ndarray | None:
    dst = os.path.join(tmp, f"f{idx:03d}.png")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", path,
         "-frames:v", "1", "-vf", f"scale={width}:-2", dst],
        check=False)
    img = cv2.imread(dst)
    return img


def label(img: np.ndarray, text: str) -> np.ndarray:
    h, w = img.shape[:2]
    bar = np.zeros((26, w, 3), np.uint8)
    cv2.putText(bar, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--width", type=int, default=426, help="tile width in px")
    ap.add_argument("--times", default=None, help="explicit comma-separated times")
    a = ap.parse_args()

    dur = probe_duration(a.video)
    if a.times:
        times = [float(x) for x in a.times.split(",") if x.strip()]
    else:
        n = max(1, a.n)
        if dur <= 0:
            raise SystemExit("cannot probe duration; pass --times")
        span = max(dur - 0.05, 0.0)
        times = [span * i / max(n - 1, 1) for i in range(n)]

    tmp = tempfile.mkdtemp(prefix="sheet_")
    try:
        tiles = []
        for i, t in enumerate(times):
            img = grab(a.video, t, tmp, i, a.width)
            if img is None:
                continue
            tiles.append(label(img, f"{t:.2f}s"))
        if not tiles:
            raise SystemExit("no frames extracted")

        tw = max(t.shape[1] for t in tiles)
        th = max(t.shape[0] for t in tiles)
        cols = max(1, min(a.cols, len(tiles)))
        rows = (len(tiles) + cols - 1) // cols
        sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
        for i, t in enumerate(tiles):
            r, c = divmod(i, cols)
            sheet[r * th:r * th + t.shape[0], c * tw:c * tw + t.shape[1]] = t
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        cv2.imwrite(a.out, sheet)
        print(f"{len(tiles)} frames, duration {dur:.2f}s -> {a.out} "
              f"({sheet.shape[1]}x{sheet.shape[0]})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
