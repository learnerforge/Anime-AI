"""Camera presets, shared by the still demo and the scene renderer.

Amplitudes are deliberately small. The compositor can only *invent* pixels
where a plate leaves its own footprint, so a large translation trades real
parallax for disocclusion smear. These values were tuned by eye at 720p: at
1.5% of frame width the smear reads as depth of field, at 4% it reads as a bug.
"""
from __future__ import annotations

from .parallax import CameraKey

PRESETS = ("dolly", "push", "drift", "tilt", "pan_right", "pan_left", "still")


def camera_path(kind: str, width: int, amp: float = 1.0) -> list[CameraKey]:
    """Build a camera path scaled to the render width.

    amp multiplies pan and zoom together, so a scene can spend a longer move
    on one shot and a shorter one on the next without new presets.
    """
    w = float(width)
    a = float(amp)

    def k(t: float, px: float, py: float, z: float) -> CameraKey:
        return CameraKey(t=t, pan_x=px * w * a, pan_y=py * w * a, zoom=z * a)

    if kind == "dolly":          # lateral truck, the classic anime establishing move
        return [k(0.0, -0.014, 0.002, 0.000),
                k(0.5, 0.000, 0.000, 0.016),
                k(1.0, 0.014, -0.002, 0.030)]
    if kind == "pan_right":      # one-directional truck, for cutting into motion
        return [k(0.0, -0.020, 0.000, 0.010),
                k(1.0, 0.020, 0.000, 0.018)]
    if kind == "pan_left":
        return [k(0.0, 0.020, 0.000, 0.010),
                k(1.0, -0.020, 0.000, 0.018)]
    if kind == "push":           # slow push-in, for a reaction or a realisation
        return [k(0.0, 0.0, 0.0, 0.000),
                k(1.0, 0.0, 0.004, 0.045)]
    if kind == "drift":          # almost static, breathing frame
        return [k(0.0, -0.005, 0.000, 0.008),
                k(0.5, 0.004, 0.002, 0.016),
                k(1.0, -0.003, -0.002, 0.010)]
    if kind == "tilt":           # crane up, for sky reveals
        return [k(0.0, 0.0, 0.012, 0.008),
                k(1.0, 0.002, -0.018, 0.026)]
    if kind == "still":          # locked-off, hold
        return [k(0.0, 0.0, 0.0, 0.0), k(1.0, 0.0, 0.0, 0.004)]
    raise ValueError(f"unknown camera path: {kind} (expected one of {PRESETS})")
