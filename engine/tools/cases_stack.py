"""Synthetic cases: semantic regions, plates, identity, QC, scene, render, CLI.

No model files needed; the only external tool used is FFmpeg for the encoder
cases. This module is imported by ``testcases.py``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types

import cv2
import numpy as np

from testcases import ENGINE, HERE, REPO, Skip, case, need


def close(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


# --------------------------------------------------------------------- semantic
@case("semantic", "prior_for strips +N suffixes and whitespace")
def _(d):
    from anime_mind.semantic import prior_for
    need(close(prior_for("sky+4"), prior_for("sky")), "sky+4")
    need(close(prior_for(" building +12 "), prior_for("building")), "building+12")
    need(close(prior_for("sky+4"), 0.0) and prior_for("building") > 0.1, "values")
    return f"sky={prior_for('sky')}, building={prior_for('building')}"


@case("semantic", "prior_for falls back to DEFAULT_PRIOR for unknown classes")
def _(d):
    from anime_mind.semantic import DEFAULT_PRIOR, prior_for
    need(prior_for("unicorn") == DEFAULT_PRIOR == prior_for(""), "unknown prior")
    return f"{DEFAULT_PRIOR}"


@case("semantic", "informative marks only pixels above 1e-6")
def _(d):
    from anime_mind.semantic import informative
    disp = np.array([[0.0, 1e-7, 1e-6, 2e-6, 0.5]], np.float32)
    got = informative(disp)
    need(got.tolist() == [[False, False, False, True, True]], str(got.tolist()))
    return str(got.tolist())


@case("semantic", "far_span falls back when fewer than 64 pixels are measured")
def _(d):
    from anime_mind.semantic import far_span
    disp = np.full((20, 20), 0.3, np.float32)
    disp[0, :10] = 0.3
    disp[0, 10:] = 0.0
    disp[1:] = 0.0                         # only 10 informative pixels
    need(close(far_span(disp), 0.12), str(far_span(disp)))
    need(close(far_span(disp, ceiling=0.05), 0.05), "ceiling not applied")
    return "0.12 fallback"


@case("semantic", "far_span takes the 10th percentile and caps at the ceiling")
def _(d):
    from anime_mind.semantic import far_span
    disp = np.zeros((20, 20), np.float32)
    vals = np.linspace(0.2, 0.8, 400, dtype=np.float32)
    disp[:20] = vals.reshape(20, 20)
    p10 = float(np.percentile(disp, 10))
    got = far_span(disp, ceiling=1.0)
    need(close(got, p10, 1e-6), f"{got} vs p10 {p10}")
    need(close(far_span(disp), 0.25), "default 0.25 ceiling did not cap p10 0.26")
    need(close(far_span(disp, ceiling=0.2), 0.2), "ceiling did not cap the span")
    need(close(far_span(disp, ceiling=0.9), p10), "high ceiling should not raise span")
    return f"p10 {got:.4f}, default cap 0.25"


@case("semantic", "nearness_of blends measured and prior by confidence")
def _(d):
    from anime_mind.semantic import nearness_of, prior_for
    need(close(nearness_of("sky", 0.5, 0.4, 0.25), 0.4), "full-confidence measured")
    prior = min(1.0, prior_for("sky") / 0.8) * 0.25
    need(close(nearness_of("sky", 0.0, 0.4, 0.25), prior), "zero confidence prior")
    mid = nearness_of("road", 0.175, 0.4, 0.25)
    expect = 0.5 * 0.4 + 0.5 * (min(1.0, prior_for("road") / 0.8) * 0.25)
    need(close(mid, expect), f"{mid} vs {expect}")
    return f"mid {mid:.4f}"


@case("semantic", "regions on an empty label map returns nothing")
def _(d):
    from anime_mind.semantic import regions
    regs, field = regions(np.zeros((0, 0), np.uint8), np.zeros((0, 0), np.float32))
    need(regs == [] and field.shape == (0, 0), "non-empty")
    regs, field = regions(np.full((16, 16), 7, np.uint8) * 0,
                          np.zeros((16, 16), np.float32), max_regions=6)
    need(len(regs) == 1 and regs[0].name == "0", f"zero label: {regs}")
    return "1 region for label 0"


@case("semantic", "a full-frame single label becomes one region")
def _(d):
    from anime_mind.semantic import regions
    labels = np.full((40, 60), 3, np.uint8)
    disp = np.full((40, 60), 0.4, np.float32)
    regs, field = regions(labels, disp, {3: "wall"})
    need(len(regs) == 1 and regs[0].name == "wall", str(regs))
    need(close(regs[0].nearness, 0.4, 1e-5) and close(regs[0].coverage, 1.0), str(regs[0]))
    need(np.allclose(field, 0.4, atol=1e-6), "field not 0.4")
    return "wall@0.4"


@case("semantic", "disconnected components of one class become +1/+2 plates")
def _(d):
    from anime_mind.semantic import regions
    h, w = 90, 150
    labels = np.zeros((h, w), np.uint8)          # sky
    labels[20:45, 10:45] = 1                     # far building
    labels[20:45, 95:140] = 1                    # second building
    labels[20:45, 55:85] = 1                     # third building
    disp = np.zeros((h, w), np.float32)
    disp[60:, :] = 0.4                           # road / earth measured
    labels[60:, :] = 2
    regs, _ = regions(labels, disp, {0: "sky", 1: "building", 2: "road"})
    buildings = sorted(r.name for r in regs if r.name.startswith("building"))
    need(buildings == ["building", "building+1", "building+2"], str(buildings))
    return ", ".join(buildings)


@case("semantic", "components below min_area are dropped, not emitted")
def _(d):
    from anime_mind.semantic import regions
    h, w = 100, 100
    labels = np.zeros((h, w), np.uint8)
    labels[60:, :] = 2
    labels[5:7, 5:7] = 1                 # 4 px = 0.04 % < 0.2 %
    disp = np.zeros((h, w), np.float32)
    disp[60:, :] = 0.4
    regs, field = regions(labels, disp, {0: "sky", 1: "unicorn", 2: "road"})
    need("unicorn" not in [r.name for r in regs], str([r.name for r in regs]))
    need(float(field.min()) >= 0 and float(field.max()) <= 1, "field range")
    return str([r.name for r in regs])


@case("semantic", "sky stays behind measured road and subject stays nearest")
def _(d):
    from anime_mind.semantic import regions
    h, w = 96, 160
    labels = np.zeros((h, w), np.uint8)          # sky
    labels[40:96, :] = 1                         # building
    labels[70:96, 16:144] = 2                    # road
    disp = np.zeros((h, w), np.float32)
    disp[70:96, 16:144] = 0.5
    disp[30:88, 60:100] = 0.9
    matte = np.zeros((h, w), np.float32)
    matte[30:88, 60:100] = 1.0
    matte = cv2.GaussianBlur(matte, (7, 7), 0)
    regs, _ = regions(labels, disp, {0: "sky", 1: "building", 2: "road"}, subject=matte)
    by = {r.name: r for r in regs}
    need({"sky", "building", "road", "subject"} <= set(by), str(sorted(by)))
    need(min(regs, key=lambda r: r.nearness).name == "sky", "sky not farthest")
    need(max(regs, key=lambda r: r.nearness).name == "subject", "subject not nearest")
    unmeasured = [r.nearness for r in regs if r.confidence < 1e-6]
    measured = [r.nearness for r in regs if r.confidence >= 0.9]
    need(max(unmeasured) < min(measured), "far field leapfrogged measured")
    return str([(r.name, round(r.nearness, 3)) for r in regs])


@case("semantic", "regions merge down to max_regions by closest nearness")
def _(d):
    from anime_mind.semantic import regions
    h, w = 96, 160
    labels = np.zeros((h, w), np.uint8)
    for i in range(6):
        labels[10 + i * 14:10 + (i + 1) * 14, :] = i + 1
    disp = np.zeros((h, w), np.float32)
    for i in range(6):
        disp[10 + i * 14:10 + (i + 1) * 14, :] = 0.1 + 0.1 * i
    names = {0: "sky", **{i + 1: f"c{i}" for i in range(6)}}
    regs, field = regions(labels, disp, names, max_regions=3, min_area=0.002)
    need(len(regs) == 3, str([r.name for r in regs]))
    need(any("+" in r.name for r in regs), "no merged +N region name")
    need(np.all((field >= 0) & (field <= 1)), "field range")
    return str([r.name for r in regs])


@case("semantic", "matte guard ring keeps the subject rim out of background regions")
def _(d):
    from anime_mind.semantic import regions
    h, w = 120, 200
    labels = np.zeros((h, w), np.uint8)
    labels[50:, :] = 1
    disp = np.zeros((h, w), np.float32)
    disp[40:100, 80:120] = 0.9
    disp[60:, :] = np.maximum(disp[60:, :], 0.3)
    matte = np.zeros((h, w), np.float32)
    matte[40:100, 80:120] = 1.0
    regs, _ = regions(labels, disp, {0: "sky", 1: "road"}, subject=matte)
    by = {r.name: r for r in regs}
    need("subject" in by and "road" in by, str(sorted(by)))
    # road region pixels must not sit inside the dilated matte guard (m > 0.1)
    r = max(3, int(round(min(h, w) / 180)))
    guard = cv2.dilate((matte > 0.1).astype(np.uint8),
                       np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    overlap = int((by["road"].mask & guard).sum())
    need(overlap == 0, f"{overlap} guarded pixels leaked into the road")
    return f"guard {r}px, overlap 0"


@case("semantic", "a matte below 1.5 % coverage is ignored by regions")
def _(d):
    from anime_mind.semantic import regions
    h, w = 80, 120
    labels = np.zeros((h, w), np.uint8)
    labels[40:] = 1
    disp = np.zeros((h, w), np.float32)
    disp[40:] = 0.4
    tiny = np.zeros((h, w), np.float32)
    tiny[10:12, 10:12] = 1.0
    base, _ = regions(labels, disp, {0: "sky", 1: "road"})
    with_tiny, _ = regions(labels, disp, {0: "sky", 1: "road"}, subject=tiny)
    need("subject" not in [r.name for r in with_tiny], "tiny matte became subject")
    need([r.name for r in base] == [r.name for r in with_tiny], "changed other regions")
    return "ignored"


@case("semantic", "a matte above 92 % coverage is ignored by regions")
def _(d):
    from anime_mind.semantic import regions
    h, w = 80, 120
    labels = np.zeros((h, w), np.uint8)
    labels[40:] = 1
    disp = np.zeros((h, w), np.float32)
    disp[40:] = 0.4
    full = np.ones((h, w), np.float32)
    full[0, 0] = 0.0
    with_full, _ = regions(labels, disp, {0: "sky", 1: "road"}, subject=full)
    need("subject" not in [r.name for r in with_full], "full matte became subject")
    return str([r.name for r in with_full])


@case("semantic", "unmapped label ids keep their numeric name")
def _(d):
    from anime_mind.semantic import regions
    labels = np.zeros((40, 60), np.uint8)
    labels[20:] = 9
    disp = np.zeros((40, 60), np.float32)
    disp[20:] = 0.5
    regs, _ = regions(labels, disp, {0: "sky"})
    need({r.name for r in regs} == {"sky", "9"}, str([r.name for r in regs]))
    return "sky, 9"


@case("semantic", "regions are sorted by nearness and tile the pixel budget")
def _(d):
    from anime_mind.semantic import regions
    h, w = 96, 160
    labels = np.zeros((h, w), np.uint8)
    labels[30:70, 20:80] = 1
    labels[60:, :] = 2
    disp = np.zeros((h, w), np.float32)
    disp[30:70, 20:80] = 0.65
    disp[60:, :] = 0.3
    regs, field = regions(labels, disp, {0: "sky", 1: "building", 2: "road"})
    ns = [r.nearness for r in regs]
    need(all(a <= b + 1e-7 for a, b in zip(ns, ns[1:])), str(ns))
    need(close(sum(r.coverage for r in regs), 1.0, 1e-6),
         f"coverage sum {sum(r.coverage for r in regs)}")
    need(float(field.min()) >= 0.0 and float(field.max()) <= 1.0, "field range")
    return f"coverage sum {sum(r.coverage for r in regs):.3f}"


# ----------------------------------------------------------------------- plates
@case("plates", "_row_interp interpolates linearly across an interior hole")
def _(d):
    from anime_mind.plates import _row_interp
    rgb = np.zeros((4, 11, 3), np.float32)
    rgb[:, :, 0] = np.arange(11, dtype=np.float32)[None, :] / 10.0
    hole = np.zeros((4, 11), bool)
    hole[:, 4:8] = True
    out = _row_interp(rgb, hole)
    need(np.allclose(out[:, 4:8, 0], np.linspace(0.3, 0.7, 5)[None, 1:5]), str(out[0, 4:8, 0]))
    need(np.array_equal(out[~hole], rgb[~hole]), "known pixels changed")
    return "0.4..0.7"


@case("plates", "_row_interp fills a full-width hole from the nearest good row")
def _(d):
    from anime_mind.plates import _row_interp
    rgb = np.zeros((5, 6, 3), np.float32)
    rgb[:, :, 1] = np.arange(5, dtype=np.float32)[:, None]
    hole = np.zeros((5, 6), bool)
    hole[1] = True
    hole[3:5] = True
    out = _row_interp(rgb, hole)
    need(np.allclose(out[1, :, 1], 0.0), f"row 1 got {out[1, 0, 1]}")
    need(np.allclose(out[3, :, 1], 2.0), f"row 3 got {out[3, 0, 1]}")
    need(np.allclose(out[4, :, 1], 2.0), f"row 4 got {out[4, 0, 1]}")
    return "nearest good row"


@case("plates", "fill_behind leaves a frame without holes untouched")
def _(d):
    from anime_mind.plates import fill_behind
    rgb = np.random.default_rng(21).random((10, 12, 3)).astype(np.float32)
    out = fill_behind(rgb, np.ones((10, 12), np.float32), hole_below=0.5)
    need(out is rgb, "returned a new array")
    return "identity"


@case("plates", "fill_behind leaves known pixels and joins both seam edges")
def _(d):
    from anime_mind.plates import fill_behind
    h, w = 32, 64
    grad = np.zeros((h, w, 3), np.float32)
    grad[..., 0] = np.linspace(0.0, 1.0, w)[None, :]
    grad[..., 1] = 0.5
    grad[..., 2] = np.linspace(1.0, 0.0, w)[None, :]
    alpha = np.ones((h, w), np.float32)
    alpha[:, 20:44] = 0.0
    out = fill_behind(grad, alpha, hole_below=0.5)
    known = alpha >= 0.5
    need(np.array_equal(out[known], grad[known]), "known pixels changed")
    step = max(float(np.abs(out[:, 19] - grad[:, 19]).max()),
               float(np.abs(out[:, 44] - grad[:, 44]).max()))
    need(step < 1e-4, f"seam step {step:.2e}")
    need(np.allclose(out[:, 20:44, 0], grad[:, 20:44, 0], atol=2e-2), "not linear across hole")
    return f"seam step {step:.1e}"


@case("plates", "hole_below=0.5 fills only below the solid-core threshold")
def _(d):
    from anime_mind.plates import fill_behind
    rgb = np.full((8, 16, 3), 0.25, np.float32)
    rgb[:, 6:10] = (0.9, 0.1, 0.1)
    alpha = np.zeros((8, 16), np.float32)
    alpha[:, 6:10] = 1.0
    alpha[:, 5] = 0.3
    alpha[:, 10] = 0.7
    out = fill_behind(rgb, alpha, hole_below=0.5)
    # alpha 0.3 < 0.5 is part of the hole; alpha 0.7 >= 0.5 is a known pixel
    need(np.allclose(out[:, 10], rgb[:, 10]), "alpha 0.7 pixel was overwritten")
    need(not np.allclose(out[:, 5], rgb[:, 5]), "alpha 0.3 pixel should have been filled")
    need(float(out[0, 5, 0]) > 0.25 and float(out[0, 5, 0]) < 0.9,
         f"fill at col 5 is {out[0, 5, 0]:.3f}, expected between the known sides")
    # with the default 0.02 threshold the soft 0.3 fringe is treated as known
    out2 = fill_behind(rgb, alpha, hole_below=0.02)
    need(np.array_equal(out2, rgb), "default threshold overwrote a soft fringe pixel")
    return "alpha .3 filled, alpha .7 known"


def _plate_fixture():
    """Small synthetic semantic stack: sky, building, road, subject."""
    h, w = 96, 160
    labels = np.zeros((h, w), np.uint8)
    labels[40:80, :] = 1
    labels[70:96, 16:144] = 2
    disp = np.zeros((h, w), np.float32)
    disp[70:96, 16:144] = 0.5
    disp[30:88, 60:100] = 0.9
    matte = np.zeros((h, w), np.float32)
    matte[30:88, 60:100] = 1.0
    matte = cv2.GaussianBlur(matte, (7, 7), 0)
    rgb = np.dstack([
        np.linspace(0.2, 0.8, w, dtype=np.float32)[None, :] * np.ones((h, 1), np.float32),
        np.linspace(0.9, 0.1, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32),
        np.full((h, w), 0.4, np.float32),
    ]).astype(np.float32)
    return labels, disp, {0: "sky", 1: "building", 2: "road"}, matte, rgb


@case("plates", "split_semantic with no regions returns one opaque plane")
def _(d):
    from anime_mind.plates import split_semantic
    rgb = np.random.default_rng(22).random((12, 16, 3)).astype(np.float32)
    field = np.full((12, 16), 0.5, np.float32)
    ps = split_semantic(rgb, [], field)
    need(len(ps) == 1 and ps[0].name == "plane" and ps[0].order == 0, str(ps))
    need(np.all(ps[0].alpha == 1.0) and close(ps[0].nearness, 0.5), "plane layer")
    return "plane"


@case("plates", "split_semantic backplate is opaque, static and order 0")
def _(d):
    from anime_mind.plates import split_semantic
    from anime_mind.semantic import regions
    labels, disp, names, matte, rgb = _plate_fixture()
    regs, field = regions(labels, disp, names, subject=matte)
    ps = split_semantic(rgb, regs, field)
    b = ps[0]
    need(b.name == "backplate" and b.order == 0 and b.nearness == 0.0, str(b.name))
    need(np.all(b.alpha == 1.0), "backplate not opaque")
    need(np.allclose(b.depth, field), "backplate depth is not the region field")
    return f"{len(ps)} plates"


@case("plates", "split_semantic orders foreground plates by nearness")
def _(d):
    from anime_mind.plates import split_semantic
    from anime_mind.semantic import regions
    labels, disp, names, matte, rgb = _plate_fixture()
    regs, field = regions(labels, disp, names, subject=matte)
    ps = split_semantic(rgb, regs, field)
    ns = [p.nearness for p in ps]
    need(all(a <= b + 1e-7 for a, b in zip(ns, ns[1:])), str(ns))
    need([p.order for p in ps] == list(range(len(ps))), "order not contiguous")
    need(ps[-1].name == "subject", ps[-1].name)
    kept = len([r for r in regs if r.nearness >= 0.02]) or len(regs)
    need(len(ps) == 1 + kept, f"{len(ps)} vs {1 + kept} (regions {[r.name for r in regs]})")
    return str([p.name for p in ps])


@case("plates", "split_semantic drop_below filters slow regions, keeps backplate")
def _(d):
    from anime_mind.plates import split_semantic
    from anime_mind.semantic import Region
    h, w = 24, 32
    rgb = np.random.default_rng(23).random((h, w, 3)).astype(np.float32)
    field = np.full((h, w), 0.5, np.float32)
    m = np.zeros((h, w), bool)
    m[:8] = True
    slow = Region("sky", m, 0.01, 0.25, 0.0)
    fast = Region("road", ~m, 0.7, 0.75, 0.0)
    ps = split_semantic(rgb, [slow, fast], field, drop_below=0.02)
    need([p.name for p in ps] == ["backplate", "road"], str([p.name for p in ps]))
    # If every region is below the threshold, all are kept as a fallback.
    slow2 = Region("sky", m, 0.001, 0.25, 0.0)
    slow3 = Region("earth", ~m, 0.002, 0.75, 0.0)
    ps2 = split_semantic(rgb, [slow2, slow3], field, drop_below=0.02)
    need([p.name for p in ps2] == ["backplate", "sky", "earth"], str([p.name for p in ps2]))
    return "filtered + fallback"


@case("plates", "split_semantic subject plate uses the soft matte as alpha")
def _(d):
    from anime_mind.plates import split_semantic
    from anime_mind.semantic import regions
    labels, disp, names, matte, rgb = _plate_fixture()
    regs, field = regions(labels, disp, names, subject=matte)
    ps = split_semantic(rgb, regs, field)
    subj = next(p for p in ps if p.name == "subject")
    need(np.allclose(subj.alpha, np.clip(matte, 0, 1), atol=1e-6), "alpha is not the matte")
    need(close(subj.nearness, 0.9, 1e-6), f"nearness {subj.nearness}")
    need(float(subj.alpha.min()) < 0.5 and float(subj.alpha.max()) == 1.0, "soft alpha")
    return "soft matte alpha"


@case("plates", "semi-transparent subject un-premultiplies against the backplate")
def _(d):
    from anime_mind.plates import split_semantic
    from anime_mind.semantic import regions
    labels, disp, names, matte, rgb = _plate_fixture()
    regs, field = regions(labels, disp, names, subject=matte)
    ps = split_semantic(rgb, regs, field)
    subj = next(p for p in ps if p.name == "subject")
    a = subj.alpha[..., None]
    rec = a * subj.rgb + (1.0 - a) * ps[0].rgb
    solid = (subj.alpha > 0.35) & (subj.alpha < 0.95)
    err = float(np.abs(rec[solid] - rgb[solid]).max())
    need(int(solid.sum()) > 10, "fixture produced too few fringe pixels")
    need(err < 1e-5, f"max err {err:.2e} over {int(solid.sum())} px")
    return f"max err {err:.1e} over {int(solid.sum())} px"


@case("plates", "split_semantic accepts uint8 RGB input")
def _(d):
    from anime_mind.plates import split_semantic
    from anime_mind.semantic import regions
    labels, disp, names, matte, rgb = _plate_fixture()
    regs, field = regions(labels, disp, names, subject=matte)
    ps = split_semantic((rgb * 255).astype(np.uint8), regs, field)
    need(ps[0].rgb.dtype == np.float32 and float(ps[0].rgb.max()) <= 1.0 + 1e-6, "not normalized")
    need(ps[0].rgb.shape == rgb.shape, "shape changed")
    return "uint8 -> float32"


@case("plates", "non-subject semantic regions get a feathered alpha")
def _(d):
    from anime_mind.plates import split_semantic
    from anime_mind.semantic import Region
    h, w = 48, 64
    rgb = np.random.default_rng(24).random((h, w, 3)).astype(np.float32)
    field = np.full((h, w), 0.5, np.float32)
    mask = np.zeros((h, w), bool)
    mask[:, 32:] = True
    ps = split_semantic(rgb, [Region("wall", mask, 0.6, 0.5, 1.0)], field)
    wall = ps[1]
    mid = int(((wall.alpha > 0.05) & (wall.alpha < 0.95)).sum())
    need(mid > 0, "no feather values")
    need(float(wall.alpha[:, :24].max()) < 1e-3, "alpha leaked far from boundary")
    return f"{mid} feathered px"


@case("plates", "plate_report rounds and preserves plate order")
def _(d):
    from anime_mind.layers import Layer
    from anime_mind.plates import plate_report
    rgb = np.zeros((4, 4, 3), np.float32)
    a = np.full((4, 4), 0.5, np.float32)
    rep = plate_report([Layer("backplate", rgb, a, 0.0, 0), Layer("road", rgb, a, 0.123456, 1)])
    need([r["name"] for r in rep] == ["backplate", "road"], str(rep))
    need(rep[1]["nearness"] == 0.1235 and rep[1]["coverage"] == 0.5, str(rep))
    return str(rep[1])


# --------------------------------------------------------------------- identity
@case("identity", "render_prompt expands the placeholder and returns its seed")
def _(d):
    from anime_mind.identity import render_prompt
    ch = {"description": "anime girl with short black hair", "seed": 44}
    p, s = render_prompt("{character}, on a rooftop at dusk", ch)
    need(p == "anime girl with short black hair, on a rooftop at dusk" and s == 44, f"{p} / {s}")
    return f"seed {s}"


@case("identity", "environment prompt does not use the character seed")
def _(d):
    from anime_mind.identity import render_prompt
    ch = {"description": "girl", "seed": 44}
    p, s = render_prompt("empty classroom at dusk", ch)
    need(p == "empty classroom at dusk" and s is None, f"{p} / {s}")
    return "None"


@case("identity", "placeholder without a character description raises ValueError")
def _(d):
    from anime_mind.identity import render_prompt
    for ch in (None, {}, {"description": "   "}, {"description": "", "seed": 3}):
        try:
            render_prompt("{character}, waving", ch)
        except ValueError:
            continue
        raise AssertionError(f"accepted {ch}")
    return "4 bad sheets rejected"


@case("identity", "character without a seed yields seed None")
def _(d):
    from anime_mind.identity import render_prompt
    p, s = render_prompt("{character}, waving", {"description": "girl"})
    need(p == "girl, waving" and s is None, f"{p} / {s}")
    return "None"


@case("identity", "prompt_for resolves explicit > character > zero seed")
def _(d):
    from anime_mind.identity import prompt_for
    sheet = {"character": {"description": "girl", "seed": 44}}
    p1, s1 = prompt_for({"prompt": "{character}, waving", "seed": 7}, sheet)
    p2, s2 = prompt_for({"prompt": "{character}, waving"}, sheet)
    p3, s3 = prompt_for({"prompt": "empty room"}, sheet)
    need(p1 == "girl, waving" and s1 == 7, f"{p1} / {s1}")
    need(s2 == 44, f"fallback seed {s2}")
    need(p3 == "empty room" and s3 == 0, f"{p3} / {s3}")
    return "7 / 44 / 0"


# --------------------------------------------------------------------------- qc
def _qc_fake():
    from anime_mind.layers import Layer
    from anime_mind.parallax import CameraKey, PlateRenderer
    h, w = 48, 64
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[..., 0] = np.linspace(0.1, 0.9, w)[None, :]
    rgb[..., 1] = np.linspace(0.2, 0.8, h)[:, None]
    rgb[..., 2] = 0.35
    box = np.zeros((h, w), np.float32)
    box[14:34, 22:42] = 1.0
    filled = rgb.copy()
    filled[box > 0.5] = (0.95, 0.05, 0.65)
    depth = np.full((h, w), 0.15, np.float32)
    plates = [Layer("backplate", filled, np.ones((h, w), np.float32), 0.0, 0, depth),
              Layer("subject", rgb, box, 0.9, 1, depth)]
    renderer = PlateRenderer(plates, 8)
    key_bgr = cv2.cvtColor((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8),
                           cv2.COLOR_RGB2BGR)
    fake = types.SimpleNamespace(key=key_bgr, plates=plates, renderer=renderer,
                                 keys=[CameraKey(0.0), CameraKey(1.0, pan_x=2.0)])
    return fake, rgb, box, plates, renderer


@case("qc", "identity_error is zero for equal frames and flags hot pixels")
def _(d):
    from anime_mind.qc import identity_error
    rng = np.random.default_rng(31)
    a = rng.random((20, 20, 3)).astype(np.float32)
    z = identity_error(a, a)
    need(z["mean"] == 0 and z["max"] == 0 and z["hot_frac"] == 0, str(z))
    b = a.copy()
    b[0, 0] = np.clip(b[0, 0] + 0.3, 0, 1)
    o = identity_error(b, a)
    need(o["hot_frac"] == round(1 / 400, 6), str(o))
    need(o["mean"] < 0.002, str(o))
    return f"hot_frac {o['hot_frac']}"


@case("qc", "invented_mask is exactly the filled hole, within quantisation")
def _(d):
    from anime_mind.qc import invented_mask
    fake, rgb, box, plates, _ = _qc_fake()
    inv = invented_mask(fake)
    need(int(inv.sum()) == int(box.sum()), f"{int(inv.sum())} vs {int(box.sum())}")
    need(np.array_equal(inv, box > 0.5), "mask differs from box")
    return f"{int(inv.sum())} invented px"


@case("qc", "exposed_fill is zero for a single-layer stack")
def _(d):
    from anime_mind.layers import Layer
    from anime_mind.parallax import CameraKey, PlateRenderer
    from anime_mind.qc import exposed_fill
    h, w = 16, 20
    rgb = np.random.default_rng(32).random((h, w, 3)).astype(np.float32)
    ps = [Layer("backplate", rgb, np.ones((h, w), np.float32), 0.0, 0, None)]
    fake = types.SimpleNamespace(plates=ps, renderer=PlateRenderer(ps, 4))
    need(exposed_fill(fake, CameraKey(0, pan_x=3.0)) == 0.0, "single layer exposed fill")
    return "0.0"


@case("qc", "exposed_fill is zero at rest and positive when the subject moves")
def _(d):
    from anime_mind.parallax import CameraKey
    from anime_mind.qc import exposed_fill, invented_mask
    fake, rgb, box, plates, renderer = _qc_fake()
    inv = invented_mask(fake)
    need(exposed_fill(fake, CameraKey(0.0), inv) == 0.0, "rest exposed fill")
    moving = exposed_fill(fake, CameraKey(1.0, pan_x=2.0), inv)
    need(0.0 < moving < 0.2, f"moving exposed fill {moving}")
    return f"{moving:.4f}"


@case("qc", "a clean synthetic shot passes measure_shot and fills the report")
def _(d):
    from anime_mind.qc import measure_shot
    fake, *_ = _qc_fake()
    rep = measure_shot(fake, samples=4)
    need(rep["passed"] and not rep["failures"], str(rep["failures"]))
    need({"samples", "identity", "flicker", "exposed_fill", "thresholds", "passed",
          "failures"} <= set(rep), str(sorted(rep)))
    # The key is stored as 8-bit BGR and compared as float RGB, so the floor is
    # quantisation (<= 0.5/255 per channel), not zero.
    need(rep["samples"] == 4 and rep["identity"]["mean"] < 0.003, str(rep["identity"]))
    need(rep["identity"]["hot_frac"] == 0.0, str(rep["identity"]))
    need(rep["flicker"]["max"] > 0, "motion produced zero flicker")
    return f"identity {rep['identity']['mean']} flicker {rep['flicker']['mean']}"


@case("qc", "a stricter threshold fails the gate and lists the failure")
def _(d):
    from anime_mind.qc import measure_shot
    fake, *_ = _qc_fake()
    strict = measure_shot(fake, samples=4, thresholds={"flicker_mean": 0.0})
    need(not strict["passed"] and any("flicker mean" in x for x in strict["failures"]),
         str(strict["failures"]))
    need(strict["thresholds"]["flicker_mean"] == 0.0, "threshold override not echoed")
    need(strict["thresholds"]["identity_mean"] == 0.005, "defaults lost")
    return strict["failures"][0]


@case("qc", "samples=1 reports zero flicker instead of NaN")
def _(d):
    from anime_mind.qc import measure_shot
    fake, *_ = _qc_fake()
    rep = measure_shot(fake, samples=1)
    need(rep["flicker"]["mean"] == 0.0 and rep["flicker"]["max"] == 0.0, str(rep["flicker"]))
    need(rep["flicker"]["p95"] == 0.0, "p95 not zero")
    return "0.0"


@case("qc", "THRESHOLDS has all five positive gates")
def _(d):
    from anime_mind.qc import THRESHOLDS
    keys = {"identity_mean", "identity_hot_frac", "flicker_mean", "flicker_max",
            "exposed_fill_max"}
    need(set(THRESHOLDS) == keys, str(sorted(THRESHOLDS)))
    need(all(0 < v < 1 for v in THRESHOLDS.values()), str(THRESHOLDS))
    return str(THRESHOLDS)


# ------------------------------------------------------------------------ scene
def _shot_stub(seconds, transition_in=None, i=0):
    from anime_mind.shot import Shot
    return Shot(f"unused{i}.png", size=(320, 180), seconds=seconds,
                transition_in=transition_in)


@case("scene", "parse_transition covers cut, dissolve, dip and bare numbers")
def _(d):
    from anime_mind.scene import parse_transition
    need(parse_transition(None, {"kind": "cut"}) == ("cut", 0.0), "None default")
    need(parse_transition(None, {"kind": "dip", "seconds": 1.2}) == ("dip", 1.2), "default")
    need(parse_transition({"kind": "dip", "seconds": 1.0}, None) == ("dip", 1.0), "dip")
    need(parse_transition({"kind": "DISSOLVE", "seconds": 0.5}, None) == ("dissolve", 0.5),
         "case-insensitive kind")
    need(parse_transition(0.8, None) == ("dissolve", 0.8), "bare positive number")
    need(parse_transition(0.0, None) == ("cut", 0.0), "zero is cut")
    need(parse_transition(-0.5, None)[0] == "cut", "negative is cut")
    return "7 forms"


@case("scene", "parse_transition rejects an unknown kind")
def _(d):
    from anime_mind.scene import parse_transition
    try:
        parse_transition({"kind": "wipe", "seconds": 1.0}, None)
    except ValueError:
        return "ValueError"
    raise AssertionError("wipe was accepted")


@case("scene", "layout with no shots raises ValueError")
def _(d):
    from anime_mind.scene import layout
    try:
        layout([])
    except ValueError:
        return "ValueError"
    raise AssertionError("empty scene accepted")


@case("scene", "cuts lay shots end to end starting at zero")
def _(d):
    from anime_mind.scene import layout
    ss = [_shot_stub(2.0, None, 0), _shot_stub(3.0, {"kind": "cut"}, 1),
          _shot_stub(1.5, None, 2)]
    p = layout(ss, {"kind": "cut"})
    need(p["starts"] == [0.0, 2.0, 5.0] and close(p["total"], 6.5), str(p))
    need(p["fade_in"] == [0.0, 0.0, 0.0] and p["fade_out"] == [0.0, 0.0, 0.0], "fades")
    need(p["transitions"] == [("cut", 0.0), ("cut", 0.0)], str(p["transitions"]))
    return f"starts {p['starts']}, total {p['total']}"


@case("scene", "a dip does not overlap and fades half out / half in")
def _(d):
    from anime_mind.scene import layout
    ss = [_shot_stub(2.0, None, 0), _shot_stub(2.0, {"kind": "dip", "seconds": 1.0}, 1)]
    p = layout(ss, {"kind": "cut"})
    need(close(p["total"], 4.0), str(p["total"]))
    need(close(p["fade_out"][0], 0.5) and close(p["fade_in"][1], 0.5), str(p))
    need(p["starts"] == [0.0, 2.0], str(p["starts"]))
    return "total 4.0"


@case("scene", "a dissolve pulls the next start back by its duration")
def _(d):
    from anime_mind.scene import layout
    ss = [_shot_stub(2.0, None, 0), _shot_stub(2.0, {"kind": "dissolve", "seconds": 0.5}, 1)]
    p = layout(ss, {"kind": "cut"})
    need(close(p["starts"][1], 1.5) and close(p["total"], 3.5), str(p))
    need(close(p["fade_out"][0], 0.5) and close(p["fade_in"][1], 0.5), "fades")
    return "starts [0, 1.5], total 3.5"


@case("scene", "a dissolve as long as a shot is rejected")
def _(d):
    from anime_mind.scene import layout
    # 1.5 s is still legal in a 2 s shot (0.5 s of unique material each side).
    ss = [_shot_stub(2.0, None, 0), _shot_stub(2.0, {"kind": "dissolve", "seconds": 1.5}, 1)]
    need(close(layout(ss, {"kind": "cut"})["starts"][1], 0.5), "1.5s dissolve should fit")
    for d in (2.0, 2.5):
        ss = [_shot_stub(2.0, None, 0),
              _shot_stub(2.0, {"kind": "dissolve", "seconds": d}, 1)]
        try:
            layout(ss, {"kind": "cut"})
        except ValueError:
            continue
        raise AssertionError(f"dissolve {d}s accepted")
    return "1.5s fits; 2.0s and 2.5s rejected"


@case("scene", "a dip whose half exceeds a shot is rejected")
def _(d):
    from anime_mind.scene import layout
    ss = [_shot_stub(0.5, None, 0), _shot_stub(2.0, {"kind": "dip", "seconds": 1.2}, 1)]
    try:
        layout(ss, {"kind": "cut"})
    except ValueError:
        return "ValueError"
    raise AssertionError("too-long dip accepted")


@case("scene", "a mixed cut/dip/dissolve timeline matches hand calculation")
def _(d):
    from anime_mind.scene import layout
    ss = [_shot_stub(3.0, None, 0), _shot_stub(3.0, {"kind": "dip", "seconds": 1.2}, 1),
          _shot_stub(3.0, {"kind": "dissolve", "seconds": 0.8}, 2),
          _shot_stub(2.0, None, 3)]
    p = layout(ss, {"kind": "cut"})
    need(np.allclose(p["starts"], [0.0, 3.0, 5.2, 8.2], atol=1e-9), str(p["starts"]))
    need(close(p["total"], 10.2), str(p["total"]))
    need(np.allclose(p["fade_out"], [0.6, 0.8, 0.0, 0.0]), str(p["fade_out"]))
    need(np.allclose(p["fade_in"], [0.0, 0.6, 0.8, 0.0]), str(p["fade_in"]))
    return f"total {p['total']:.2f}"


@case("scene", "cut mix is one-hot inside shots and empty after the scene")
def _(d):
    from anime_mind.scene import layout, mix
    ss = [_shot_stub(2.0, None, 0), _shot_stub(2.0, {"kind": "cut"}, 1)]
    p = layout(ss, {"kind": "cut"})
    need(np.allclose(mix(p, ss, 1.0)[0], [1.0, 0.0]), str(mix(p, ss, 1.0)))
    need(close(mix(p, ss, 1.0)[1], 0.0), "background during shot")
    need(np.allclose(mix(p, ss, 2.5)[0], [0.0, 1.0]), str(mix(p, ss, 2.5)))
    w, bg = mix(p, ss, 5.0)
    need(np.allclose(w, [0.0, 0.0]) and close(bg, 1.0), f"{w}, {bg}")
    return "one-hot"


@case("scene", "dip mix reaches full dip colour at the join midpoint")
def _(d):
    from anime_mind.scene import layout, mix
    ss = [_shot_stub(2.0, None, 0), _shot_stub(2.0, {"kind": "dip", "seconds": 1.0}, 1)]
    p = layout(ss, {"kind": "cut"})
    w, bg = mix(p, ss, 2.0)
    need(np.allclose(w, [0.0, 0.0], atol=1e-9) and close(bg, 1.0), f"{w}, {bg}")
    w1, bg1 = mix(p, ss, 1.75)
    # fade_out progress 0.25s into a 0.5s fade: smoothstep(0.5)=0.5
    need(close(w1[0], 0.5, 1e-6) and close(bg1, 0.5, 1e-6), f"{w1}, {bg1}")
    w2, bg2 = mix(p, ss, 2.25)
    need(close(w2[1], 0.5, 1e-6) and close(bg2, 0.5, 1e-6), f"{w2}, {bg2}")
    return "bg 1.0 at join"


@case("scene", "dissolve mix is a 50/50 crossfade at the midpoint")
def _(d):
    from anime_mind.scene import layout, mix
    ss = [_shot_stub(2.0, None, 0), _shot_stub(2.0, {"kind": "dissolve", "seconds": 0.5}, 1)]
    p = layout(ss, {"kind": "cut"})
    w, bg = mix(p, ss, 1.75)
    need(np.allclose(w, [0.5, 0.5], atol=1e-6) and close(bg, 0.0, 1e-9), f"{w}, {bg}")
    need(np.allclose(mix(p, ss, 1.0)[0], [1.0, 0.0], atol=1e-9), "before overlap")
    need(np.allclose(mix(p, ss, 2.5)[0], [0.0, 1.0], atol=1e-9), "after overlap")
    return "0.5/0.5"


@case("scene", "weights plus dip background form a convex combination everywhere")
def _(d):
    from anime_mind.scene import layout, mix
    ss = [_shot_stub(3.0, None, 0), _shot_stub(3.0, {"kind": "dip", "seconds": 1.2}, 1),
          _shot_stub(3.0, {"kind": "dissolve", "seconds": 0.8}, 2)]
    p = layout(ss, {"kind": "cut"})
    worst = 0.0
    for t in np.linspace(0.0, p["total"], 601):
        w, bg = mix(p, ss, float(t))
        worst = max(worst, abs(sum(w) + bg - 1.0))
        need(all(x >= -1e-9 for x in w) and bg >= -1e-9, f"negative weight at {t}")
    need(worst < 1e-5, f"max deviation {worst:.2e}")
    return f"max deviation {worst:.1e}"


@case("scene", "DEFAULT_DIP is near-black with a warm bias")
def _(d):
    from anime_mind.scene import DEFAULT_DIP
    need(len(DEFAULT_DIP) == 3 and max(DEFAULT_DIP) < 0.08, str(DEFAULT_DIP))
    need(DEFAULT_DIP[0] > DEFAULT_DIP[1] and DEFAULT_DIP[0] >= DEFAULT_DIP[2], "not warm")
    return str(DEFAULT_DIP)


# ----------------------------------------------------------------------- render
def _decode_frames(path):
    cap = cv2.VideoCapture(path)
    n = 0
    size = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        size = (frame.shape[1], frame.shape[0])
        n += 1
    cap.release()
    return n, size


def _smoke_layers(h=72, w=128):
    from anime_mind.layers import split_layers
    yy = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]
    disp = np.repeat(yy, w, axis=1) * 0.9 + 0.05
    rgb = np.dstack([disp * 0.6 + 0.2, disp * 0.4 + 0.3,
                     np.full_like(disp, 0.5)]).astype(np.float32)
    return split_layers(rgb, disp, n=3)


@case("render", "encode_frames writes a decodable MP4 and reports counts")
def _(d):
    from anime_mind.render import encode_frames
    out = os.path.join(d, "a.mp4")
    size = (160, 90)
    def prod(k):
        f = np.zeros((90, 160, 3), np.float32)
        f[..., 0] = k / 8.0
        return f
    st = encode_frames(prod, out, n_frames=8, out_fps=12, size=size, progress=False)
    need(os.path.exists(out) and os.path.getsize(out) > 1000, "file missing/empty")
    need(st["frames_written"] == 8 and st["frames_unique"] == 8, str(st))
    need(st["size"] == [160, 90] and st["out_fps"] == 12, str(st))
    n, got = _decode_frames(out)
    need(n == 8 and got == size, f"decoded {n} frames at {got}")
    return f"decoded {n} frames"


@case("render", "encode_frames repeat=2 duplicates every frame (on twos)")
def _(d):
    from anime_mind.render import encode_frames
    out = os.path.join(d, "twos.mp4")
    st = encode_frames(lambda k: np.full((90, 160, 3), k / 8.0, np.float32), out,
                       n_frames=8, out_fps=24, size=(160, 90), repeat=2, progress=False)
    need(st["frames_written"] == 16 and st["frames_unique"] == 8, str(st))
    n, _ = _decode_frames(out)
    need(n == 16, f"decoded {n} frames, expected 16")
    return f"16 written / {n} decoded"


@case("render", "render_shot returns measured stats for a synthetic stack")
def _(d):
    from anime_mind.camera import camera_path
    from anime_mind.render import render_shot
    layers = _smoke_layers()
    out = os.path.join(d, "shot.mp4")
    st = render_shot(layers, camera_path("drift", 128), out, duration=0.5,
                     out_fps=24, progress=False)
    need(st["frames_unique"] == 12 and st["frames_written"] == 12, str(st))
    need(st["render_fps"] == 24 and st["margin_px"] > 8, str(st))
    need({"out", "size", "render_s", "s_per_frame", "realtime_x"} <= set(st), str(sorted(st)))
    n, got = _decode_frames(out)
    need(n == 12 and got == (128, 72), f"decoded {n} at {got}")
    return f"{n} frames, margin {st['margin_px']}px"


@case("render", "render_shot twos halves unique fps and doubles written frames")
def _(d):
    from anime_mind.camera import camera_path
    from anime_mind.render import render_shot
    out = os.path.join(d, "shot_twos.mp4")
    st = render_shot(_smoke_layers(), camera_path("push", 128), out, duration=0.5,
                     out_fps=24, twos=True, progress=False)
    need(st["render_fps"] == 12 and st["frames_unique"] == 6, str(st))
    need(st["frames_written"] == 12, str(st))
    n, _ = _decode_frames(out)
    need(n == 12, f"decoded {n}")
    return f"{st['frames_unique']} unique -> {n} written"


@case("render", "compose_frame is deterministic, bounded and in 0..1")
def _(d):
    from anime_mind.camera import camera_path
    from anime_mind.parallax import PlateRenderer
    from anime_mind.render import compose_frame
    layers = _smoke_layers()
    r = PlateRenderer(layers, 16)
    cam = camera_path("drift", 128)[1]
    a = compose_frame(r, cam, 0.5, seed=3)
    b = compose_frame(r, cam, 0.5, seed=3)
    need(a.shape == (72, 128, 3) and a.dtype == np.float32, f"{a.shape} {a.dtype}")
    need(np.array_equal(a, b), "not deterministic")
    need(np.isfinite(a).all() and float(a.min()) >= 0.0 and float(a.max()) <= 1.0, "range")
    return f"{a.shape}, seed-stable"


@case("render", "zero camera with all effects off reproduces a single-layer key")
def _(d):
    from anime_mind.layers import Layer
    from anime_mind.parallax import CameraKey, PlateRenderer
    from anime_mind.render import compose_frame
    rng = np.random.default_rng(41)
    rgb = rng.random((30, 50, 3)).astype(np.float32)
    a = np.ones((30, 50), np.float32)
    r = PlateRenderer([Layer("p", rgb, a, 0.5, 0, None)], 8)
    f = compose_frame(r, CameraKey(0.0), 0.0, fog=0.0, dust=0.0, grain=0.0,
                      bloom_on=False, ca=False, grade_on=False)
    need(np.allclose(f, rgb, atol=1e-6), f"max err {np.abs(f - rgb).max()}")
    return "exact"


@case("render", "heavy fog at zero camera pulls a far field toward the fog colour")
def _(d):
    from anime_mind.camera import camera_path
    from anime_mind.parallax import PlateRenderer
    from anime_mind.render import compose_frame
    layers = _smoke_layers()
    r = PlateRenderer(layers, 16)
    cam = camera_path("drift", 128)[0]
    clear = compose_frame(r, cam, 0.0, fog=0.0, dust=0.0, grain=0.0,
                          bloom_on=False, ca=False)
    heavy = compose_frame(r, cam, 0.0, fog=6.0, dust=0.0, grain=0.0,
                          bloom_on=False, ca=False)
    need(float(heavy.std()) < 0.35 * float(clear.std()), "fog did not collapse contrast")
    need(abs(float(heavy.mean()) - 0.833) < 0.08, f"mean {heavy.mean():.3f}")
    return f"std {clear.std():.3f} -> {heavy.std():.3f}"


class _FakeShot:
    def __init__(self, size, seconds, colour, transition_in=None, name="fake"):
        self.size = size
        self.seconds = seconds
        self.colour = np.array(colour, np.float32)
        self.transition_in = transition_in
        self.stats = {"image": name, "seconds": seconds}

    def frame(self, local, index=0):
        return np.broadcast_to(self.colour, (self.size[1], self.size[0], 3)).copy()


@case("render", "render_scene writes an MP4 and metrics for a two-shot cut")
def _(d):
    from anime_mind.scene import render_scene
    ss = [_FakeShot((160, 90), 0.5, (0.8, 0.2, 0.2), None, "a"),
          _FakeShot((160, 90), 0.5, (0.2, 0.2, 0.8), {"kind": "cut"}, "b")]
    out = os.path.join(d, "scene.mp4")
    st = render_scene(ss, out, fps=10, dip_colour=(0.05, 0.04, 0.03), progress=False)
    need(os.path.exists(out) and os.path.exists(out.rsplit(".", 1)[0] + "_metrics.json"),
         "mp4 or metrics missing")
    need(st["shots"] == 2 and st["frames_written"] == 10 and st["frames_unique"] == 10, str(st))
    need(st["starts"] == [0.0, 0.5] and st["transitions"] == [{"kind": "cut", "seconds": 0.0}],
         str(st))
    need(len(st["per_shot"]) == 2, "per_shot stats missing")
    n, got = _decode_frames(out)
    need(n == 10 and got == (160, 90), f"decoded {n} at {got}")
    return f"{n} frames, {st['duration_s']}s"


@case("render", "render_scene dissolves overlap and shorten the timeline")
def _(d):
    from anime_mind.scene import render_scene
    ss = [_FakeShot((160, 90), 0.5, (0.8, 0.2, 0.2), None, "a"),
          _FakeShot((160, 90), 0.5, (0.2, 0.2, 0.8), {"kind": "dissolve", "seconds": 0.2}, "b")]
    out = os.path.join(d, "dissolve.mp4")
    st = render_scene(ss, out, fps=10, progress=False)
    need(close(st["duration_s"], 0.8) and st["starts"] == [0.0, 0.3], str(st))
    need(st["transitions"] == [{"kind": "dissolve", "seconds": 0.2}], str(st["transitions"]))
    need(st["frames_written"] == 8, str(st["frames_written"]))
    return f"starts {st['starts']}, {st['frames_written']} frames"


@case("render", "render_scene rejects shots with different delivery sizes")
def _(d):
    from anime_mind.scene import render_scene
    ss = [_FakeShot((160, 90), 0.5, (0.8, 0.2, 0.2)),
          _FakeShot((320, 180), 0.5, (0.2, 0.2, 0.8))]
    try:
        render_scene(ss, os.path.join(d, "bad.mp4"), fps=10, progress=False)
    except ValueError:
        return "ValueError"
    raise AssertionError("mismatched sizes accepted")


# -------------------------------------------------------------------------- CLI
def _run(args, cwd=REPO, timeout=120):
    return subprocess.run([sys.executable] + args, cwd=cwd, capture_output=True,
                          text=True, timeout=timeout)


@case("cli", "selftest.py exits 0 and reports all checks passed")
def _(d):
    p = _run([os.path.join(HERE, "selftest.py")])
    need(p.returncode == 0 and "all checks passed" in p.stdout,
         f"rc {p.returncode}: {p.stdout[-300:]} {p.stderr[-300:]}")
    ok = p.stdout.count("  ok    ")
    need(ok >= 60, f"only {ok} checks")
    return f"{ok} checks"


@case("cli", "scene.py --help exposes the QC and fallback flags")
def _(d):
    p = _run([os.path.join(ENGINE, "scene.py"), "--help"])
    need(p.returncode == 0, p.stderr[-300:])
    for flag in ("--qc", "--qc-samples", "--no-matte", "--no-upscale", "--plates", "--no-encode"):
        need(flag in p.stdout, f"missing {flag}")
    return "all flags present"


@case("cli", "keys.py --help and sheet.py --help exit cleanly")
def _(d):
    for tool in ("keys.py", "sheet.py"):
        p = _run([os.path.join(HERE, tool), "--help"])
        need(p.returncode == 0 and "usage" in p.stdout.lower(), f"{tool}: {p.stderr[-200:]}")
    return "keys.py, sheet.py"


@case("cli", "demo_still.py --help exits cleanly")
def _(d):
    p = _run([os.path.join(ENGINE, "demo_still.py"), "--help"])
    need(p.returncode == 0 and "--image" in p.stdout, p.stderr[-300:])
    return "ok"


@case("cli", "keys.py skips existing keys, writes a manifest, loads no model")
def _(d):
    out = os.path.join(d, "sheet_out")
    os.makedirs(out)
    open(os.path.join(out, "existing.png"), "wb").write(b"not read because it exists")
    sheet = {
        "size": [768, 448], "steps": 26, "cfg": 7.5,
        "negative": "lowres", "transition": {"kind": "cut"},
        "keys": [{"file": "existing.png", "seed": 123,
                  "prompt": "empty classroom at dusk"}],
    }
    sp = os.path.join(d, "sheet.json")
    json.dump(sheet, open(sp, "w", encoding="utf-8"))
    p = _run([os.path.join(HERE, "keys.py"), "--sheet", sp, "--out", out], timeout=90)
    need(p.returncode == 0, f"rc {p.returncode}: {p.stderr[-400:]}")
    need("skip" in p.stdout and "keys sheet complete" in p.stdout, p.stdout[-300:])
    man = json.load(open(os.path.join(out, "keys.json"), encoding="utf-8"))
    need(len(man) == 1 and man[0].get("skipped") is True and man[0]["seed"] == 123, str(man))
    need(open(os.path.join(out, "existing.png"), "rb").read().startswith(b"not read"),
         "existing file was overwritten")
    return "skipped + manifest"


@case("cli", "keys.py fails loudly when {character} has no description")
def _(d):
    out = os.path.join(d, "bad_out")
    sheet = {"keys": [{"file": "x.png", "seed": 1, "prompt": "{character}, waving"}]}
    sp = os.path.join(d, "bad_sheet.json")
    json.dump(sheet, open(sp, "w", encoding="utf-8"))
    p = _run([os.path.join(HERE, "keys.py"), "--sheet", sp, "--out", out], timeout=90)
    need(p.returncode != 0, "bad sheet returned success")
    need("no character description" in (p.stderr + p.stdout), (p.stderr + p.stdout)[-300:])
    return f"rc {p.returncode}"


@case("cli", "testcases.py --list reports the full case count")
def _(d):
    p = _run([os.path.join(HERE, "testcases.py"), "--list"], timeout=90)
    need(p.returncode == 0, p.stderr[-300:])
    lines = [l for l in p.stdout.splitlines() if l.strip()]
    need(len(lines) >= 100, f"only {len(lines)} listed lines")
    need("synthetic" in lines[-1] and "total" in lines[-1], lines[-1])
    return lines[-1].strip()
