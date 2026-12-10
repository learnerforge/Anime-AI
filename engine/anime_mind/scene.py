"""A scene is an edit list: shots, durations, and transitions between them.

This is the unit that matters. A single 8-second move is a demo; two shots cut
together is a scene, and cutting is how anime is actually assembled -- shot
length carries the emotion far more than any single frame.

Three transitions, because they are not interchangeable:

    cut        instant. The default, and the most common by far.
    dissolve   d seconds of overlap. Only reads well between related images;
               between unrelated scenes it looks like a rendering fault.
    dip        fade through a colour over d seconds, no overlap. This is what
               anime uses for "time passed" or a memory, and it is much more
               robust than a dissolve because it never shows two scenes at once.

Compositing is one convex combination:
    frame = sum(w_i * shot_i) + (1 - sum(w_i)) * dip_colour
so weights need not be normalised, and a dip simply drives the sum to zero.
"""
from __future__ import annotations

import time

import numpy as np

from .atmosphere import flat
from .render import encode_frames, write_json
from .shot import Shot

DEFAULT_DIP = (0.045, 0.032, 0.040)   # near-black with a warm bias, not pure black


def _smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def _ramp(x: float, d: float) -> float:
    """0 below x=0, 1 above x=d, smooth between. d<=0 is a hard edge."""
    if d <= 1e-6:
        return 1.0 if x >= 0.0 else 0.0
    return _smoothstep(x / d)


def parse_transition(spec, default) -> tuple[str, float]:
    """Accept {"kind": "dip", "seconds": 1.0}, a bare number (dissolve), or None."""
    t = default if spec is None else spec
    if t is None:
        return "cut", 0.0
    if isinstance(t, (int, float)):
        return ("dissolve" if float(t) > 0 else "cut"), float(t)
    kind = str(t.get("kind", "cut")).lower()
    seconds = float(t.get("seconds", 0.0))
    if kind not in ("cut", "dissolve", "dip"):
        raise ValueError(f"unknown transition kind: {kind}")
    return kind, seconds


def layout(shots: list[Shot], default_transition=None) -> dict:
    """Start times and fade windows for every shot."""
    n = len(shots)
    if n == 0:
        raise ValueError("no shots")
    starts = [0.0]
    fade_in = [0.0] * n
    fade_out = [0.0] * n
    kinds: list[tuple[str, float]] = []

    for i in range(1, n):
        kind, d = parse_transition(shots[i].transition_in, default_transition)
        prev = shots[i - 1]
        if kind == "dissolve" and d > 0:
            if d >= min(prev.seconds, shots[i].seconds):
                raise ValueError(
                    f"dissolve {d}s before shot {i + 1} is not shorter than both "
                    f"adjacent shots ({prev.seconds}s, {shots[i].seconds}s)")
            starts.append(starts[i - 1] + prev.seconds - d)
            fade_out[i - 1] = d
            fade_in[i] = d
        elif kind == "dip" and d > 0:
            if d / 2 > min(prev.seconds, shots[i].seconds):
                raise ValueError(
                    f"dip {d}s before shot {i + 1} is too long for the shots it "
                    f"joins ({prev.seconds}s, {shots[i].seconds}s)")
            starts.append(starts[i - 1] + prev.seconds)
            fade_out[i - 1] = d / 2
            fade_in[i] = d / 2
        else:
            starts.append(starts[i - 1] + prev.seconds)
        kinds.append((kind, d))

    total = starts[-1] + shots[-1].seconds
    return {"starts": starts, "fade_in": fade_in, "fade_out": fade_out,
            "total": total, "transitions": kinds}


def mix(plan: dict, shots: list[Shot], t: float) -> tuple[list[float], float]:
    """Per-shot weights at time t, and how much dip colour to show."""
    w = []
    for i, s in enumerate(shots):
        fin = _ramp(t - plan["starts"][i], plan["fade_in"][i])
        fout = _ramp(plan["starts"][i] + s.seconds - t, plan["fade_out"][i])
        w.append(fin * fout)
    total = sum(w)
    bg = max(0.0, 1.0 - total)
    if total > 1.0 + 1e-6:                   # three-way overlap safety
        w = [x / total for x in w]
        bg = 0.0
    return w, bg


def render_scene(shots: list[Shot], out_path: str, fps: int = 24,
                 default_transition=None, dip_colour=DEFAULT_DIP,
                 crf: int = 16, preset: str = "medium",
                 progress: bool = True) -> dict:
    """Render an edit list to one MP4. Shots must already be built."""
    plan = layout(shots, default_transition)
    total = plan["total"]
    n_frames = max(1, int(round(total * fps)))
    size = shots[0].size
    for s in shots[1:]:
        if s.size != size:
            raise ValueError("all shots must share a delivery size")

    acc = np.zeros((size[1], size[0], 3), np.float32)
    tmp = np.zeros_like(acc)
    bgp = flat(size[1], size[0], tuple(dip_colour))
    t0 = time.time()

    def producer(k: int) -> np.ndarray:
        t = k / fps
        ws, bg = mix(plan, shots, t)
        acc.fill(0.0)
        for i, wi in enumerate(ws):
            if wi <= 1e-4:
                continue
            local = (t - plan["starts"][i]) / max(shots[i].seconds, 1e-6)
            f = shots[i].frame(local, index=k)
            if wi >= 0.9999:
                acc[:] = f
            else:
                np.multiply(f, wi, out=tmp)
                np.add(acc, tmp, out=acc)
        if bg > 1e-4:
            np.multiply(bgp, bg, out=tmp)
            np.add(acc, tmp, out=acc)
        return acc

    stats = encode_frames(producer, out_path, n_frames, fps, size, crf=crf,
                          preset=preset, progress=progress, label="scene frame")
    elapsed = time.time() - t0
    stats.update({
        "shots": len(shots),
        "duration_s": round(total, 3),
        "starts": [round(s, 3) for s in plan["starts"]],
        "transitions": [{"kind": k, "seconds": round(d, 3)}
                        for k, d in plan["transitions"]],
        "dip_colour": list(dip_colour),
        "scene_render_s": round(elapsed, 2),
        "realtime_x": round(total / max(elapsed, 1e-6), 2),
        "per_shot": [s.stats for s in shots],
    })
    write_json(out_path.rsplit(".", 1)[0] + "_metrics.json", stats)
    return stats
