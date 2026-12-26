"""Synthetic cases: low-level math, image ops, camera, atmosphere, layers.

No model files and no GPU. This module is imported by ``testcases.py``; the
``@case`` decorator registers each function.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from testcases import case, need


def close(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


# --------------------------------------------------------------------- image_ops
@case("image_ops", "fit cover returns exact size")
def _(d):
    rng = np.random.default_rng(0)
    src = rng.integers(0, 255, (100, 200, 3), dtype=np.uint8)
    out = __import__("anime_mind.image_ops", fromlist=["fit"]).fit(src, (160, 90), "cover")
    need(out.shape == (90, 160, 3), f"shape {out.shape}")
    return str(out.shape)


@case("image_ops", "fit cover keeps pixel density for portrait source")
def _(d):
    from anime_mind.image_ops import fit
    rng = np.random.default_rng(1)
    src = rng.integers(0, 255, (300, 100, 3), dtype=np.uint8)
    out = fit(src, (160, 90), "cover")
    need(out.shape == (90, 160, 3), f"shape {out.shape}")
    return str(out.shape)


@case("image_ops", "fit stretch returns exact size and keeps uniform colour")
def _(d):
    from anime_mind.image_ops import fit
    src = np.full((17, 53, 3), (10, 120, 230), np.uint8)
    out = fit(src, (40, 30), "stretch")
    need(out.shape == (30, 40, 3), f"shape {out.shape}")
    spread = int(np.ptp(out, axis=(0, 1)).max())
    need(spread <= 2, f"uniform source drifted by {spread} levels")
    return f"{out.shape}, max per-channel spread {spread} level(s)"


@case("image_ops", "fit cover preserves a constant colour")
def _(d):
    from anime_mind.image_ops import fit
    src = np.full((60, 60, 3), (12, 34, 56), np.uint8)
    out = fit(src, (96, 54), "cover")
    need(int(np.abs(out.astype(np.int16) - np.array((12, 34, 56))).max()) <= 1,
         f"max drift {int(np.abs(out.astype(np.int16) - np.array((12, 34, 56))).max())}")
    return "ok"


@case("image_ops", "fit cover centre-crops a landscape source")
def _(d):
    from anime_mind.image_ops import fit
    src = np.zeros((100, 300, 3), np.uint8)
    src[:, :150] = (0, 0, 255)       # BGR red on the left half
    src[:, 150:] = (255, 0, 0)       # BGR blue on the right half
    out = fit(src, (160, 90), "cover")
    # scale 0.9 => 270 wide, centre crop starts at x=55; boundary at output x=95
    left = out[:, 10].mean(axis=0)
    right = out[:, 150].mean(axis=0)
    need(left[2] > 200 and left[0] < 50, f"left is not red: {left}")
    need(right[0] > 200 and right[2] < 50, f"right is not blue: {right}")
    return "red left, blue right"


@case("image_ops", "parse_size accepts spaced and uppercase forms")
def _(d):
    from anime_mind.image_ops import parse_size
    need(parse_size("1280x720") == (1280, 720), "plain form")
    need(parse_size(" 1920 X 1080 ") == (1920, 1080), "spaced uppercase form")
    return "1280x720 / 1920x1080"


@case("image_ops", "parse_size rejects malformed sizes with SystemExit")
def _(d):
    from anime_mind.image_ops import parse_size
    for bad in ("abc", "1280", "1280x", "x720", "12x34x56"):
        try:
            parse_size(bad)
        except SystemExit:
            continue
        raise AssertionError(f"{bad!r} was accepted")
    return "5 bad forms rejected"


@case("image_ops", "load_bgr raises SystemExit for a missing file")
def _(d):
    from anime_mind.image_ops import load_bgr
    try:
        load_bgr(os.path.join(d, "does_not_exist.png"))
    except SystemExit:
        return "SystemExit"
    raise AssertionError("missing file did not raise SystemExit")


@case("image_ops", "load_bgr round-trips BGR pixel values")
def _(d):
    from anime_mind.image_ops import load_bgr
    src = np.zeros((12, 16, 3), np.uint8)
    src[..., 0] = 7
    src[..., 1] = 128
    src[..., 2] = 249
    p = os.path.join(d, "tiny.png")
    cv2.imwrite(p, src)
    got = load_bgr(p)
    need(got.shape == src.shape and np.array_equal(got, src), "pixels changed")
    return "exact"


# ------------------------------------------------------------------------ camera
@case("camera", "PRESETS lists exactly the seven supported paths")
def _(d):
    from anime_mind.camera import PRESETS
    need(PRESETS == ("dolly", "push", "drift", "tilt", "pan_right", "pan_left", "still"),
         str(PRESETS))
    return f"{len(PRESETS)} presets"


@case("camera", "every preset starts at exact zero")
def _(d):
    from anime_mind.camera import PRESETS, camera_path
    for name in PRESETS:
        k0 = camera_path(name, 1280)[0]
        need(k0.t == 0.0 and k0.pan_x == 0.0 and k0.pan_y == 0.0
             and k0.zoom == 0.0 and k0.roll == 0.0, f"{name}: {k0}")
    return "7 presets"


@case("camera", "every preset ends at t=1 with finite values")
def _(d):
    from anime_mind.camera import PRESETS, camera_path
    for name in PRESETS:
        ks = camera_path(name, 1280)
        need(ks[-1].t == 1.0, f"{name} last t {ks[-1].t}")
        vals = [ks[-1].pan_x, ks[-1].pan_y, ks[-1].zoom, ks[-1].roll]
        need(all(np.isfinite(vals)), f"{name} non-finite: {vals}")
    return "7 presets"


@case("camera", "amp scales pan and zoom linearly")
def _(d):
    from anime_mind.camera import camera_path
    a = camera_path("dolly", 1280, 1.0)[-1]
    b = camera_path("dolly", 1280, 0.5)[-1]
    need(close(b.pan_x, a.pan_x * 0.5) and close(b.pan_y, a.pan_y * 0.5)
         and close(b.zoom, a.zoom * 0.5), f"{a} vs {b}")
    return f"pan_x {a.pan_x:.2f} -> {b.pan_x:.2f}"


@case("camera", "amp=0 collapses every preset to rest")
def _(d):
    from anime_mind.camera import PRESETS, camera_path
    for name in PRESETS:
        for k in camera_path(name, 1280, 0.0):
            need(k.pan_x == 0.0 and k.pan_y == 0.0 and k.zoom == 0.0, f"{name}: {k}")
    return "7 presets"


@case("camera", "pan scales linearly with render width")
def _(d):
    from anime_mind.camera import camera_path
    a = camera_path("pan_right", 640)[-1]
    b = camera_path("pan_right", 1280)[-1]
    need(close(b.pan_x, 2.0 * a.pan_x) and close(b.pan_x, 0.04 * 1280), str(b.pan_x))
    return f"{a.pan_x:.1f}px -> {b.pan_x:.1f}px"


@case("camera", "unknown camera name raises ValueError")
def _(d):
    from anime_mind.camera import camera_path
    try:
        camera_path("orbit", 1280)
    except ValueError:
        return "ValueError"
    raise AssertionError("unknown preset accepted")


@case("camera", "still preset holds pan at zero and only breathes zoom")
def _(d):
    from anime_mind.camera import camera_path
    ks = camera_path("still", 1280)
    need(all(k.pan_x == 0 and k.pan_y == 0 and k.roll == 0 for k in ks), str(ks))
    need(ks[-1].zoom > 0, "still has no breath")
    return f"zoom {ks[-1].zoom}"


@case("camera", "pan_left is the mirror of pan_right")
def _(d):
    from anime_mind.camera import camera_path
    r = camera_path("pan_right", 1280)[-1]
    l = camera_path("pan_left", 1280)[-1]
    need(l.pan_x == -r.pan_x and l.pan_y == r.pan_y and l.zoom == r.zoom,
         f"{l} vs {r}")
    return f"{l.pan_x:.1f}px"


@case("camera", "tilt ends with negative pan_y (crane up)")
def _(d):
    from anime_mind.camera import camera_path
    k = camera_path("tilt", 1280)[-1]
    need(k.pan_y < 0 < k.pan_x and k.zoom > 0, str(k))
    return f"pan_y {k.pan_y:.1f}px"


@case("camera", "preset key times are strictly ascending inside 0..1")
def _(d):
    from anime_mind.camera import PRESETS, camera_path
    for name in PRESETS:
        ts = [k.t for k in camera_path(name, 1280)]
        need(ts[0] == 0.0 and ts[-1] == 1.0 and all(b > a for a, b in zip(ts, ts[1:])),
             f"{name}: {ts}")
    return "ok"


# ---------------------------------------------------------------------- parallax
@case("parallax", "sample_path of empty keys is a zero key at t")
def _(d):
    from anime_mind.parallax import sample_path
    k = sample_path([], 0.37)
    need(k.t == 0.37 and k.pan_x == k.pan_y == k.zoom == k.roll == 0.0, str(k))
    return "zero"


@case("parallax", "sample_path clamps outside the key range")
def _(d):
    from anime_mind.parallax import CameraKey, sample_path
    ks = [CameraKey(0.2, pan_x=10), CameraKey(0.8, pan_x=90)]
    need(sample_path(ks, 0.0).pan_x == 10 and sample_path(ks, 1.0).pan_x == 90, "clamp")
    return "10..90"


@case("parallax", "sample_path uses smoothstep between keys")
def _(d):
    from anime_mind.parallax import CameraKey, sample_path
    ks = [CameraKey(0.0, pan_x=0), CameraKey(1.0, pan_x=100)]
    need(close(sample_path(ks, 0.5).pan_x, 50.0), "midpoint")
    # smoothstep(0.25) = 0.25^2 * (3 - 0.5) = 0.15625; linear would be 25
    need(close(sample_path(ks, 0.25).pan_x, 15.625), str(sample_path(ks, 0.25).pan_x))
    return "15.625 at u=0.25"


@case("parallax", "sample_path sorts unsorted keys")
def _(d):
    from anime_mind.parallax import CameraKey, sample_path
    a = sample_path([CameraKey(0, pan_x=0), CameraKey(1, pan_x=100)], 0.3).pan_x
    b = sample_path([CameraKey(1, pan_x=100), CameraKey(0, pan_x=0)], 0.3).pan_x
    need(close(a, b), f"{a} vs {b}")
    return f"{a:.3f}"


@case("parallax", "sample_path hits interior keys exactly and interpolates roll")
def _(d):
    from anime_mind.parallax import CameraKey, sample_path
    ks = [CameraKey(0, roll=0), CameraKey(0.5, roll=4, zoom=0.1),
          CameraKey(1, roll=8, zoom=0.2)]
    k = sample_path(ks, 0.5)
    need(close(k.roll, 4) and close(k.zoom, 0.1), str(k))
    need(close(sample_path(ks, 0.75).roll, 6.0), str(sample_path(ks, 0.75).roll))
    return "roll 4 @ .5, 6 @ .75"


@case("parallax", "required_margin returns 4 for no keys")
def _(d):
    from anime_mind.parallax import required_margin
    need(required_margin([], (720, 1280)) == 4, str(required_margin([], (720, 1280))))
    return "4px"


@case("parallax", "required_margin baseline for zero camera is 8px")
def _(d):
    from anime_mind.parallax import CameraKey, required_margin
    need(required_margin([CameraKey(0.0), CameraKey(1.0)], (720, 1280)) == 8, "baseline")
    return "8px"


@case("parallax", "required_margin covers pan_x + pan_y")
def _(d):
    from anime_mind.parallax import CameraKey, required_margin
    m = required_margin([CameraKey(0, pan_x=10, pan_y=5)], (720, 1280))
    need(m == 23, str(m))
    return f"{m}px"


@case("parallax", "required_margin adds half the zoom span")
def _(d):
    from anime_mind.parallax import CameraKey, required_margin
    m = required_margin([CameraKey(0, zoom=0.1)], (720, 1280))
    need(m == 72, str(m))
    return f"{m}px"


@case("parallax", "required_margin adds the roll sweep")
def _(d):
    from anime_mind.parallax import CameraKey, required_margin
    m = required_margin([CameraKey(0, roll=1.0)], (720, 1280))
    need(m == 20, str(m))
    return f"{m}px"


def _grad_layers(h=72, w=128):
    from anime_mind.layers import Layer
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    rgb = np.dstack([np.repeat(yy, w, 1), np.repeat(yy, w, 1) * 0.5,
                     np.full((h, w), 0.3, np.float32)]).astype(np.float32)
    a = np.ones((h, w), np.float32)
    dep = np.repeat(yy, w, 1)
    return rgb, a, dep


@case("parallax", "PlateRenderer sorts plates by order")
def _(d):
    from anime_mind.layers import Layer
    from anime_mind.parallax import PlateRenderer
    rgb, a, dep = _grad_layers()
    p1 = Layer("near", rgb, a, 0.9, 1, dep)
    p0 = Layer("far", rgb * 0.5, a, 0.1, 0, dep)
    r = PlateRenderer([p1, p0], 8)
    need([p.name for p in r.layers] == ["far", "near"], str([p.name for p in r.layers]))
    return "far, near"


@case("parallax", "plate motion weight is nearness**gamma")
def _(d):
    from anime_mind.layers import Layer
    from anime_mind.parallax import PlateRenderer
    rgb, a, dep = _grad_layers()
    ls = [Layer("a", rgb, a, 0.0, 0, None), Layer("b", rgb, a, 0.5, 1, None),
          Layer("c", rgb, a, 1.0, 2, None)]
    r = PlateRenderer(ls, 8, gamma=1.4)
    need(r.weight[0] == 0.0 and r.weight[2] == 1.0, str(r.weight))
    need(close(r.weight[1], 0.5 ** 1.4, 1e-6), str(r.weight[1]))
    return f"0.5**1.4 = {r.weight[1]:.4f}"


@case("parallax", "matrix is exact identity at zero camera")
def _(d):
    from anime_mind.layers import Layer
    from anime_mind.parallax import CameraKey, PlateRenderer
    rgb, a, dep = _grad_layers()
    r = PlateRenderer([Layer("p", rgb, a, 0.8, 0, dep)], 8)
    m = r.matrix(0, CameraKey(t=0.0))
    need(np.allclose(m, [[1, 0, 0], [0, 1, 0]], atol=1e-12), str(m))
    return "identity"


@case("parallax", "matrix zoom scales around the canvas centre")
def _(d):
    from anime_mind.layers import Layer
    from anime_mind.parallax import CameraKey, PlateRenderer
    rgb, a, dep = _grad_layers()
    r = PlateRenderer([Layer("p", rgb, a, 1.0, 0, dep)], 8)
    m = r.matrix(0, CameraKey(0.0, zoom=0.1))
    need(close(m[0, 0], 1.1) and close(m[1, 1], 1.1), str(m))
    cx, cy = r.centre
    px = m[0, 0] * cx + m[0, 2]
    py = m[1, 1] * cy + m[1, 2]
    need(close(px, cx, 1e-5) and close(py, cy, 1e-5), f"centre moved to {px},{py}")
    return "1.1 around centre"


@case("parallax", "matrix translation is scaled by nearness and pan")
def _(d):
    from anime_mind.layers import Layer
    from anime_mind.parallax import CameraKey, PlateRenderer
    rgb, a, dep = _grad_layers()
    ls = [Layer("back", rgb, a, 0.5, 0, dep), Layer("front", rgb, a, 1.0, 1, dep)]
    r = PlateRenderer(ls, 8, gamma=2.0)
    cam = CameraKey(0.0, pan_x=20.0, pan_y=-4.0)
    mb, mf = r.matrix(0, cam), r.matrix(1, cam)
    need(close(mb[0, 2], 5.0) and close(mb[1, 2], -1.0), f"back {mb[:, 2]}")
    need(close(mf[0, 2], 20.0) and close(mf[1, 2], -4.0), f"front {mf[:, 2]}")
    return f"back {mb[0, 2]:.1f}px, front {mf[0, 2]:.1f}px"


@case("parallax", "matrix roll rotates by the requested degrees")
def _(d):
    from anime_mind.layers import Layer
    from anime_mind.parallax import CameraKey, PlateRenderer
    rgb, a, dep = _grad_layers()
    r = PlateRenderer([Layer("p", rgb, a, 1.0, 0, dep)], 8)
    m = r.matrix(0, CameraKey(0.0, roll=10.0))
    c = np.cos(np.radians(10.0))
    need(close(m[0, 0], c, 1e-6) and close(m[0, 1], np.sin(np.radians(10.0)), 1e-6), str(m))
    return "cos/sin 10 deg"


@case("parallax", "warp at zero camera reproduces plate RGB and alpha")
def _(d):
    from anime_mind.layers import Layer
    from anime_mind.parallax import CameraKey, PlateRenderer
    rgb, a, dep = _grad_layers()
    r = PlateRenderer([Layer("p", rgb, a, 0.8, 0, dep)], 8)
    out_rgb, out_a, out_d = r.warp(0, CameraKey(0.0), with_depth=True)
    need(np.allclose(out_rgb, rgb, atol=1e-6), f"rgb max {np.abs(out_rgb - rgb).max()}")
    need(np.allclose(out_a, a, atol=1e-6), "alpha changed")
    need(np.allclose(out_d, dep, atol=1e-6), "depth changed")
    return "exact"


@case("parallax", "warp_onto_canvas matches the alpha warp")
def _(d):
    from anime_mind.layers import Layer
    from anime_mind.parallax import CameraKey, PlateRenderer
    rgb, a, dep = _grad_layers()
    r = PlateRenderer([Layer("p", rgb, a, 0.8, 0, dep)], 8)
    cam = CameraKey(0.0, pan_x=6.0, zoom=0.05, roll=2.0)
    need(np.allclose(r.warp_onto_canvas(a, 0, cam), r.warp(0, cam)[1], atol=1e-6),
         "single-channel warp differs")
    return "same"


@case("parallax", "a nearness=0 plate ignores pan and zoom (roll is global)")
def _(d):
    from anime_mind.layers import Layer
    from anime_mind.parallax import CameraKey, PlateRenderer
    rgb, a, dep = _grad_layers()
    r = PlateRenderer([Layer("sky", rgb, a, 0.0, 0, dep)], 8)
    r0 = r.warp(0, CameraKey(0.0))[0]
    r1 = r.warp(0, CameraKey(0.0, pan_x=50.0, pan_y=30.0, zoom=0.2))[0]
    need(np.array_equal(r0, r1), "far plate moved under pan/zoom")
    m = r.matrix(0, CameraKey(0.0, pan_x=50.0, pan_y=30.0, zoom=0.2, roll=5.0))
    need(close(m[0, 0], np.cos(np.radians(5.0)), 1e-6), "roll is expected to be global")
    return "0 px under pan/zoom; roll global"


@case("parallax", "disocclusion_fraction counts only opaque -> empty pixels")
def _(d):
    from anime_mind.parallax import disocclusion_fraction
    before = np.array([[1.0, 1.0, 0.2], [0.8, 0.6, 0.0]], np.float32)
    need(close(disocclusion_fraction(before, before), 0.0), "same frame")
    need(close(disocclusion_fraction(before, np.zeros_like(before)), 4.0 / 6.0), "all empty")
    after = np.full_like(before, 0.06)
    need(close(disocclusion_fraction(before, after), 0.0), "0.06 is not empty")
    after2 = np.full_like(before, 0.04)
    need(close(disocclusion_fraction(before, after2), 4.0 / 6.0), "0.04 is empty")
    return "4/6"


# --------------------------------------------------------------------- atmosphere
@case("atmosphere", "fog_transmission follows Beer-Lambert and clamps z")
def _(d):
    from anime_mind.atmosphere import fog_transmission
    z = np.array([[-1.0, 0.0, 0.5, 1.0, 2.0]], np.float32)
    t = fog_transmission(z, 0.2, near_m=0.8, far_m=18.0)
    need(close(t[0, 0], np.exp(-0.2 * 0.8), 1e-6), "z<0 clamp")
    need(close(t[0, 1], np.exp(-0.2 * 0.8), 1e-6), "z=0")
    need(close(t[0, 2], np.exp(-0.2 * (0.8 + 17.2 * 0.5)), 1e-6), "z=0.5")
    need(close(t[0, 3], np.exp(-0.2 * 18.0), 1e-6), "z=1")
    need(close(t[0, 4], t[0, 3], 1e-6), "z>1 clamp")
    need(bool(np.all(np.diff(t[0]) <= 0)), "not monotone")
    return "matches exp(-beta*d)"


@case("atmosphere", "apply_fog beta=0 is a no-op identity")
def _(d):
    from anime_mind.atmosphere import apply_fog
    rgb = np.random.default_rng(2).random((8, 9, 3)).astype(np.float32)
    z = np.random.default_rng(3).random((8, 9)).astype(np.float32)
    out = apply_fog(rgb, z, 0.0)
    need(out is rgb, "did not return the input")
    return "identity"


@case("atmosphere", "apply_fog at large beta converges on the fog colour")
def _(d):
    from anime_mind.atmosphere import apply_fog
    rgb = np.full((8, 8, 3), 0.05, np.float32)
    z = np.zeros((8, 8), np.float32)
    out = apply_fog(rgb, z, 100.0, color=(0.8, 0.82, 0.88))
    need(np.allclose(out, np.array([0.8, 0.82, 0.88]), atol=1e-5), str(out.mean(axis=(0, 1))))
    return "fog colour"


@case("atmosphere", "fog_inplace blends per plate with exp(-beta*d)")
def _(d):
    from anime_mind.atmosphere import fog_inplace
    base = np.full((16, 16, 3), 0.25, np.float32)
    near = fog_inplace(base.copy(), 1.0, 2.0, color=(0.8, 0.8, 0.8))
    far = fog_inplace(base.copy(), 0.0, 2.0, color=(0.8, 0.8, 0.8))
    t_near = np.exp(-2.0 * 0.8)
    need(np.allclose(near, 0.8 + t_near * (0.25 - 0.8), atol=1e-5), f"near {near.mean()}")
    need(np.allclose(far, 0.8, atol=1e-4), f"far {far.mean()}")
    need(float(far.mean()) > float(near.mean()), "far plate is not foggier")
    return f"near {near.mean():.3f}, far {far.mean():.3f}"


@case("atmosphere", "fog_inplace beta=0 leaves pixels untouched")
def _(d):
    from anime_mind.atmosphere import fog_inplace
    base = np.random.default_rng(4).random((10, 10, 3)).astype(np.float32)
    out = fog_inplace(base.copy(), 0.0, 0.0)
    need(np.array_equal(out, base), "beta=0 changed pixels")
    return "identity"


@case("atmosphere", "fog_field_inplace matches the analytic per-pixel result")
def _(d):
    from anime_mind.atmosphere import fog_field_inplace
    rng = np.random.default_rng(5)
    rgb = rng.random((17, 23, 3)).astype(np.float32)
    near = rng.random((17, 23)).astype(np.float32)
    beta, color = 0.35, (0.7, 0.75, 0.85)
    d = 0.8 + 17.2 * (1.0 - near)
    t = np.exp(-beta * d)[..., None]
    expect = np.array(color, np.float32) + t * (rgb - np.array(color, np.float32))
    out = fog_field_inplace(rgb.copy(), near, beta, color=color)
    need(np.allclose(out, expect, atol=2e-5), f"max err {np.abs(out - expect).max()}")
    return f"max err {float(np.abs(out - expect).max()):.1e}"


@case("atmosphere", "fog_field_inplace beta=0 is a no-op")
def _(d):
    from anime_mind.atmosphere import fog_field_inplace
    rgb = np.random.default_rng(6).random((9, 11, 3)).astype(np.float32)
    near = np.random.default_rng(7).random((9, 11)).astype(np.float32)
    out = fog_field_inplace(rgb.copy(), near, 0.0)
    need(np.array_equal(out, rgb), "beta=0 changed pixels")
    return "identity"


@case("atmosphere", "dust is deterministic for equal seed and time")
def _(d):
    from anime_mind.atmosphere import add_dust
    base = np.full((80, 120, 3), 0.25, np.float32)
    a = add_dust(base, 0.0, seed=7, opacity=0.35)
    b = add_dust(base, 0.0, seed=7, opacity=0.35)
    need(np.array_equal(a, b), "same seed/time differs")
    need(not np.array_equal(a, base), "dust did nothing")
    c = add_dust(base, 1.0, seed=7, opacity=0.35)
    need(not np.array_equal(a, c), "dust ignored time")
    return "deterministic"


@case("atmosphere", "dust count=0 is a no-op")
def _(d):
    from anime_mind.atmosphere import dust_inplace
    base = np.full((16, 16, 3), 0.25, np.float32)
    out = dust_inplace(base.copy(), 0.0, count=0)
    need(np.array_equal(out, base), "count=0 changed pixels")
    return "identity"


@case("atmosphere", "dust brightness rises with opacity")
def _(d):
    from anime_mind.atmosphere import dust_inplace
    base = np.full((80, 120, 3), 0.25, np.float32)
    lo = dust_inplace(base.copy(), 0.0, opacity=0.2) - base
    hi = dust_inplace(base.copy(), 0.0, opacity=0.4) - base
    need(float(hi.mean()) > float(lo.mean()) > 0.0,
         f"lo {lo.mean():.5f}, hi {hi.mean():.5f}")
    return f"mean delta {lo.mean():.4f} -> {hi.mean():.4f}"


@case("atmosphere", "bloom on a dark frame is a no-op")
def _(d):
    from anime_mind.atmosphere import bloom
    base = np.full((32, 32, 3), 0.2, np.float32)
    out = bloom(base, threshold=0.82, strength=0.28)
    need(np.allclose(out, base, atol=1e-6), "dark frame bloomed")
    return "identity"


@case("atmosphere", "bloom spreads a bright highlight into its neighbourhood")
def _(d):
    from anime_mind.atmosphere import bloom
    base = np.full((64, 64, 3), 0.1, np.float32)
    base[28:36, 28:36] = 1.0
    out = bloom(base, threshold=0.6, strength=0.5, radius=20.0)
    ring = out[24:28, 28:36].mean() - base[24:28, 28:36].mean()
    need(ring > 0.005, f"ring delta {ring:.5f}")
    need(float(out.min()) >= 0.0 and float(out.max()) <= 1.0, "out of range")
    return f"halo +{ring:.3f}"


@case("atmosphere", "bloom is deterministic")
def _(d):
    from anime_mind.atmosphere import bloom
    base = np.full((40, 40, 3), 0.2, np.float32)
    base[18:22, 18:22] = 1.0
    need(np.array_equal(bloom(base), bloom(base)), "two calls differ")
    return "deterministic"


@case("atmosphere", "grade is identity with neutral parameters")
def _(d):
    from anime_mind.atmosphere import grade
    rng = np.random.default_rng(8)
    base = rng.random((21, 31, 3)).astype(np.float32)
    out = grade(base, t=0.3, warmth=1.0, contrast=1.0, vignette=0.0, grain=0.0, seed=3)
    need(np.array_equal(out, base), "neutral grade changed pixels")
    return "identity"


@case("atmosphere", "grade contrast pivots around mid-grey")
def _(d):
    from anime_mind.atmosphere import grade
    base = np.full((8, 8, 3), 0.5, np.float32)
    out = grade(base, warmth=1.0, contrast=1.2, vignette=0.0, grain=0.0)
    need(np.allclose(out, 0.5, atol=1e-5), f"mean {out.mean()}")
    dark = grade(np.full((8, 8, 3), 0.25, np.float32), warmth=1.0, contrast=1.2,
                 vignette=0.0, grain=0.0)
    need(float(dark.mean()) < 0.25, f"dark {dark.mean()} not darkened")
    bright = grade(np.full((8, 8, 3), 0.75, np.float32), warmth=1.0, contrast=1.2,
                   vignette=0.0, grain=0.0)
    need(float(bright.mean()) > 0.75, f"bright {bright.mean()} not brightened")
    return "pivot holds"


@case("atmosphere", "grade warmth shifts red up and blue down in RGB order")
def _(d):
    from anime_mind.atmosphere import grade
    out = grade(np.full((8, 8, 3), 0.5, np.float32), warmth=1.1, contrast=1.0,
                vignette=0.0, grain=0.0)
    need(np.allclose(out[0, 0], [0.55, 0.5, 0.45], atol=1e-5), str(out[0, 0]))
    return "R .55 / B .45"


@case("atmosphere", "grade vignette darkens corners more than the centre")
def _(d):
    from anime_mind.atmosphere import grade
    out = grade(np.full((60, 80, 3), 0.6, np.float32), warmth=1.0, contrast=1.0,
                vignette=0.5, grain=0.0)
    need(float(out[0, 0].mean()) < float(out[30, 40].mean()) - 0.1,
         f"corner {out[0, 0].mean():.3f}, centre {out[30, 40].mean():.3f}")
    return f"corner {out[0, 0].mean():.3f} vs centre {out[30, 40].mean():.3f}"


@case("atmosphere", "grade grain is seeded and time-indexed")
def _(d):
    from anime_mind.atmosphere import grade
    base = np.full((32, 32, 3), 0.5, np.float32)
    a = grade(base, t=0.0, warmth=1.0, contrast=1.0, vignette=0.0, grain=0.03, seed=1)
    b = grade(base, t=0.0, warmth=1.0, contrast=1.0, vignette=0.0, grain=0.03, seed=1)
    c = grade(base, t=0.0, warmth=1.0, contrast=1.0, vignette=0.0, grain=0.03, seed=2)
    e = grade(base, t=0.002, warmth=1.0, contrast=1.0, vignette=0.0, grain=0.03, seed=1)
    need(np.array_equal(a, b), "same seed differs")
    need(not np.array_equal(a, c), "seed ignored")
    need(not np.array_equal(a, e), "time index ignored")
    return "seeded"


@case("atmosphere", "chroma_edges px=0 is a no-op and px=1 touches only edges")
def _(d):
    from anime_mind.atmosphere import chroma_aberration
    rng = np.random.default_rng(9)
    base = rng.random((40, 64, 3)).astype(np.float32)
    need(np.array_equal(chroma_aberration(base, 0), base), "px=0 changed pixels")
    out = chroma_aberration(base, 1)
    need(np.array_equal(out[:, 16:48], base[:, 16:48]), "centre columns changed")
    need(float(np.abs(out[:, :8] - base[:, :8]).max()) > 0.0, "left band unchanged")
    return "edges only"


@case("atmosphere", "non-mutating wrappers leave their input untouched")
def _(d):
    from anime_mind.atmosphere import add_dust, bloom, chroma_aberration, grade
    base = np.random.default_rng(10).random((36, 48, 3)).astype(np.float32)
    snap = base.copy()
    for fn in (lambda x: bloom(x, threshold=0.2), grade,
               lambda x: add_dust(x, 0.5), chroma_aberration):
        fn(base)
        need(np.array_equal(base, snap), f"{fn} mutated its input")
    return "4 wrappers"


# ------------------------------------------------------------------------- layers
@case("layers", "_edges de-duplicates piled-up quantiles")
def _(d):
    from anime_mind.layers import _edges
    z = np.zeros(1000, np.float64)
    z[-200:] = np.linspace(0.1, 0.9, 200)
    e = _edges(z, 5)
    need(len(e) >= 2, str(e))
    need(all(b > a + 1e-5 for a, b in zip(e, e[1:])), f"not strictly increasing: {e}")
    return f"{len(e) - 1} non-empty bands"


@case("layers", "split_layers n=1 gives one opaque backplate")
def _(d):
    from anime_mind.layers import split_layers
    rng = np.random.default_rng(11)
    rgb = rng.random((40, 64, 3)).astype(np.float32)
    disp = np.tile(np.linspace(1, 0, 64, dtype=np.float32), (40, 1))
    ls = split_layers(rgb, disp, n=1)
    need(len(ls) == 1, str(len(ls)))
    need(np.all(ls[0].alpha == 1.0), "backplate not opaque")
    return "1 plate"


@case("layers", "split_layers bands are depth-ordered and opaque at the back")
def _(d):
    from anime_mind.layers import split_layers
    h, w = 64, 96
    disp = np.tile(np.linspace(0.0, 1.0, w, dtype=np.float32), (h, 1))
    rgb = np.dstack([disp, 1 - disp, np.full_like(disp, 0.5)])
    ls = split_layers(rgb, disp, n=4)
    need(len(ls) >= 3, f"{len(ls)} plates")
    need(all(a.nearness <= b.nearness + 1e-6 for a, b in zip(ls, ls[1:])),
         str([l.nearness for l in ls]))
    need(np.all(ls[0].alpha == 1.0), "back alpha not 1")
    need([l.order for l in ls] == list(range(len(ls))), "order not 0..n-1")
    need(all(l.depth is not None and np.isfinite(l.depth).all() for l in ls), "depth")
    return f"{len(ls)} bands"


@case("layers", "split_layers constant depth collapses to one plane")
def _(d):
    from anime_mind.layers import split_layers
    rgb = np.full((24, 32, 3), 0.4, np.float32)
    ls = split_layers(rgb, np.full((24, 32), 0.5, np.float32), n=4)
    need(len(ls) == 1 and ls[0].name == "plane", str([l.name for l in ls]))
    need(ls[0].alpha.min() == 1.0 and close(ls[0].nearness, 0.5), "plane layer")
    return "plane"


@case("layers", "subject becomes one rigid nearest plate")
def _(d):
    from anime_mind.layers import split_layers
    h, w = 96, 128
    disp = np.tile(np.linspace(0.0, 0.4, w, dtype=np.float32), (h, 1))
    disp[20:70, 48:80] = 0.92
    rgb = np.dstack([disp, 1 - disp, np.full_like(disp, 0.3)])
    matte = np.zeros((h, w), np.float32)
    matte[20:70, 48:80] = 1.0
    matte = cv2.GaussianBlur(matte, (7, 7), 0)
    ls = split_layers(rgb, disp, n=3, subject=matte)
    names = [l.name for l in ls]
    need(names[-1] == "subject", str(names))
    subj = ls[-1]
    need(close(subj.nearness, 0.92) and np.allclose(subj.depth, 0.92), "subject depth")
    need(np.all(ls[0].alpha == 1.0), "backplate not opaque")
    return f"{len(ls)} plates, subject nearness {subj.nearness:.2f}"


@case("layers", "a near-empty matte is ignored")
def _(d):
    from anime_mind.layers import split_layers
    h, w = 96, 128
    disp = np.tile(np.linspace(0.0, 1.0, w, dtype=np.float32), (h, 1))
    rgb = np.dstack([disp, 1 - disp, np.full_like(disp, 0.3)])
    matte = np.zeros((h, w), np.float32)
    matte[40:42, 60:62] = 1.0          # 4 / 12288 px < 1.5 %
    plain = split_layers(rgb, disp, n=3)
    with_m = split_layers(rgb, disp, n=3, subject=matte)
    need([l.name for l in plain] == [l.name for l in with_m], "tiny matte used")
    return f"{len(plain)} bands, matte ignored"


@case("layers", "a near-full matte is ignored")
def _(d):
    from anime_mind.layers import split_layers
    h, w = 96, 128
    disp = np.tile(np.linspace(0.0, 1.0, w, dtype=np.float32), (h, 1))
    rgb = np.dstack([disp, 1 - disp, np.full_like(disp, 0.3)])
    matte = np.ones((h, w), np.float32)
    matte[0, 0] = 0.0                  # > 92 % coverage
    plain = split_layers(rgb, disp, n=3)
    with_m = split_layers(rgb, disp, n=3, subject=matte)
    need("subject" not in [l.name for l in with_m], "full matte used")
    need([l.name for l in plain] == [l.name for l in with_m], "changed band split")
    return f"{len(plain)} bands, matte ignored"


@case("layers", "subject with too little visible background falls back")
def _(d):
    from anime_mind.layers import split_layers
    h, w = 8, 8
    disp = np.tile(np.linspace(0.0, 1.0, w, dtype=np.float32), (h, 1))
    rgb = np.dstack([disp, 1 - disp, np.full_like(disp, 0.3)])
    matte = np.zeros((h, w), np.float32)
    matte[0, 0:2] = 1.0                # coverage in range, background 62 px < 64
    ls = split_layers(rgb, disp, n=2, subject=matte)
    need("subject" not in [l.name for l in ls], str([l.name for l in ls]))
    return "fallback to bands"


@case("layers", "save_layers writes readable RGBA PNGs")
def _(d):
    from anime_mind.layers import save_layers
    h, w = 32, 48
    disp = np.tile(np.linspace(0, 1, w, dtype=np.float32), (h, 1))
    rgb = np.dstack([disp, 1 - disp, np.full_like(disp, 0.5)])
    ls = __import__("anime_mind.layers", fromlist=["split_layers"]).split_layers(rgb, disp, n=2)
    paths = save_layers(ls, os.path.join(d, "layers"), prefix="l")
    need(len(paths) == len(ls), f"{len(paths)} files for {len(ls)} layers")
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        need(im is not None and im.shape == (h, w, 4), f"bad PNG {p}: {None if im is None else im.shape}")
    return f"{len(paths)} RGBA PNGs"


@case("layers", "_soft_mask feathers a boundary into intermediate values")
def _(d):
    from anime_mind.layers import _soft_mask
    cond = np.zeros((32, 32), bool)
    cond[:, 16:] = True
    m = _soft_mask(cond, 5)
    need(float(m.min()) >= 0.0 and float(m.max()) <= 1.0, "range")
    mid = float(((m > 0.05) & (m < 0.95)).sum())
    need(mid > 0, "no intermediate pixels")
    need(m[:, :4].max() < 0.01 and m[:, 28:].min() > 0.99, "core not clean")
    return f"{mid} feathered px"


# ---------------------------------------------------------------- tokenizer/ddim
@case("tokenizer", "bytes_to_unicode is a 256-entry bijection with GPT-2 space")
def _(d):
    from anime_mind.clip_bpe import bytes_to_unicode
    m = bytes_to_unicode()
    need(len(m) == 256 and len(set(m.values())) == 256, "not a bijection")
    need(m[32] == "\u0120", f"space maps to {m[32]!r}")
    need(m[ord("A")] == "A", "ascii letters must map to themselves")
    return "256 unique"


@case("ddim", "final DDIM step lands exactly on the x0 prediction")
def _(d):
    from anime_mind.sd15 import DDIM
    s = DDIM(10)
    x = np.zeros((1, 2, 2, 2), np.float32)
    eps = np.ones_like(x)
    y = s.step(eps, x, s.steps - 1)
    a_t = s.alphas_cumprod[int(s.timesteps[-1])]
    x0 = -np.sqrt(1 - a_t) * eps / np.sqrt(a_t)
    need(np.allclose(y, np.clip(x0, -4, 4), atol=1e-6), str(y.ravel()[0]))
    return f"{float(y.ravel()[0]):.5f}"


@case("ddim", "intermediate DDIM step follows the a_prev formula")
def _(d):
    from anime_mind.sd15 import DDIM
    s = DDIM(12)
    rng = np.random.default_rng(12)
    x = rng.standard_normal((1, 4, 2, 2)).astype(np.float32)
    eps = rng.standard_normal((1, 4, 2, 2)).astype(np.float32)
    i = 3
    y = s.step(eps, x, i)
    a_t = s.alphas_cumprod[int(s.timesteps[i])]
    a_p = s.alphas_cumprod[int(s.timesteps[i + 1])]
    x0 = np.clip((x - np.sqrt(1 - a_t) * eps) / np.sqrt(a_t), -4, 4)
    need(np.allclose(y, np.sqrt(a_p) * x0 + np.sqrt(1 - a_p) * eps, atol=1e-5), "mismatch")
    return "matches"


@case("ddim", "DDIM time schedule is deterministic and exact")
def _(d):
    from anime_mind.sd15 import DDIM
    a, b = DDIM(26), DDIM(26)
    need(np.array_equal(a.timesteps, b.timesteps), "not deterministic")
    need(len(a.timesteps) == 26 and int(a.timesteps[0]) == 999 and int(a.timesteps[-1]) == 0,
         str(a.timesteps))
    return "26 steps 999..0"
