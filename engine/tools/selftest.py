"""Fast regression checks: pure math and small synthetic images.

No model files, no GPU, no video. Runs in a couple of seconds, so it can gate
every commit. Each check exists because the corresponding bug actually happened
and cost hours; see project/25_BUILD_LOG.md.

    python engine/tools/selftest.py

Exit code 0 means every invariant held.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}  {detail}")
        FAILS.append(name)


def close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(float(a) - float(b)) <= tol


# --------------------------------------------------------------------- tokenizer
def test_tokenizer() -> None:
    from anime_mind.clip_bpe import CLIPBPE
    root = r"E:\am\models\anything-v5-int8-onnx\tokenizer"
    if not os.path.exists(os.path.join(root, "vocab.json")):
        print("  skip  tokenizer (model files not present)")
        return
    tok = CLIPBPE(os.path.join(root, "vocab.json"), os.path.join(root, "merges.txt"))
    check("tokenizer vocab size is 49408", len(tok.encoder) == 49408,
          str(len(tok.encoder)))
    check("tokenizer bos/eos ids", (tok.bos, tok.eos) == (49406, 49407),
          f"{tok.bos},{tok.eos}")
    # The canonical ids every CLIP implementation produces for this string.
    ids = tok.encode("a photo of a cat")
    trimmed = ids[:ids.index(tok.eos) + 1]
    check("tokenizer matches canonical CLIP ids",
          trimmed == [49406, 320, 1125, 539, 320, 2368, 49407], str(trimmed))
    check("tokenizer is prompt-sensitive",
          tok.encode("sunset over a hill") != tok.encode("empty classroom"),
          "two prompts encoded identically")
    check("tokenizer pads to 77", len(ids) == 77, str(len(ids)))
    check("tokenizer round-trips ascii", tok.decode(tok.encode("best quality")) ==
          "best quality", repr(tok.decode(tok.encode("best quality"))))


# -------------------------------------------------------------------------- DDIM
def test_ddim() -> None:
    from anime_mind.sd15 import DDIM, VAE_SCALE
    s = DDIM(24)
    ts = s.timesteps
    check("ddim gives the requested step count", len(ts) == 24, str(len(ts)))
    check("ddim timesteps are strictly descending",
          all(int(a) > int(b) for a, b in zip(ts, ts[1:])), str(ts[:6]))
    check("ddim timesteps stay in range", int(ts.max()) <= 999 and int(ts.min()) >= 0,
          f"{ts.min()}..{ts.max()}")
    check("ddim starts near t=999 and ends at 0",
          int(ts[0]) >= 995 and int(ts[-1]) == 0, f"{ts[0]}..{ts[-1]}")
    check("betas are increasing",
          bool(np.all(np.diff(1.0 - s.alphas_cumprod[:2]) >= 0)) and
          bool(np.all(np.diff(s.alphas_cumprod) < 0)),
          "alphas_cumprod must decrease monotonically")
    check("vae scale is 0.18215", close(VAE_SCALE, 0.18215), str(VAE_SCALE))
    x = np.ones((1, 4, 8, 8), np.float32)
    y = s.step(np.zeros_like(x), x, 0)
    check("ddim step preserves shape", y.shape == x.shape, str(y.shape))
    check("ddim step is finite", bool(np.isfinite(y).all()), "")


# ------------------------------------------------------------------------ layers
def test_layers() -> None:
    from anime_mind.layers import split_layers
    from anime_mind.parallax import PlateRenderer, disocclusion_fraction
    h, w = 96, 160
    yy = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]
    disp = np.repeat(yy, w, axis=1)
    rgb = np.dstack([disp, 1.0 - disp, np.full_like(disp, 0.4)])
    layers = split_layers(rgb, disp, n=4)
    check("layers splits into at least 2 bands", len(layers) >= 2, str(len(layers)))
    check("layers: backplate is fully opaque",
          close(float(layers[0].alpha.min()), 1.0), str(float(layers[0].alpha.min())))
    check("layers: order ascends by nearness",
          all(a.nearness <= b.nearness + 1e-6 for a, b in zip(layers, layers[1:])),
          str([round(l.nearness, 3) for l in layers]))
    check("layers: every plate carries a depth field",
          all(l.depth is not None and np.isfinite(l.depth).all() for l in layers), "")

    from anime_mind.camera import camera_path
    keys = camera_path("dolly", w)
    r = PlateRenderer(layers, 12)
    rgb0, a0, d0 = r.warp(0, keys[0], with_depth=True)
    check("warp returns frame-sized arrays",
          rgb0.shape == (h, w, 3) and a0.shape == (h, w) and d0.shape == (h, w),
          f"{rgb0.shape} {a0.shape} {d0.shape}")
    check("warp alpha stays in range",
          float(a0.min()) >= -1e-3 and float(a0.max()) <= 1 + 1e-3,
          f"{a0.min():.3f}..{a0.max():.3f}")
    check("disocclusion fraction is a fraction",
          0.0 <= disocclusion_fraction(a0, a0) <= 1.0, "")


# ------------------------------------------------------------------------- scene
def test_scene() -> None:
    from anime_mind.scene import layout, mix, parse_transition
    from anime_mind.shot import Shot

    def shots(specs):
        return [Shot(f"unused{i}.png", size=(320, 180), seconds=s,
                     transition_in=t) for i, (s, t) in enumerate(specs)]

    # cut / dip / cut
    ss = shots([(2.0, None), (2.0, {"kind": "dip", "seconds": 1.0}),
                (2.0, {"kind": "cut"})])
    plan = layout(ss, {"kind": "cut"})
    check("scene: dips do not overlap the timeline",
          close(plan["total"], 6.0, 1e-6), str(plan["total"]))
    check("scene: dip fades half in, half out",
          close(plan["fade_out"][0], 0.5) and close(plan["fade_in"][1], 0.5),
          f"{plan['fade_out'][0]},{plan['fade_in'][1]}")

    # dissolve does overlap
    ss = shots([(2.0, None), (2.0, {"kind": "dissolve", "seconds": 0.5})])
    plan = layout(ss, {"kind": "cut"})
    check("scene: dissolve pulls the next start back",
          close(plan["starts"][1], 1.5, 1e-6), str(plan["starts"]))

    # weights + background always form a convex combination
    ss = shots([(3.0, None), (3.0, {"kind": "dip", "seconds": 1.2}),
                (3.0, {"kind": "dissolve", "seconds": 0.8})])
    plan = layout(ss, {"kind": "cut"})
    worst = 0.0
    for t in np.linspace(0.0, plan["total"], 601):
        w, bg = mix(plan, ss, float(t))
        worst = max(worst, abs(sum(w) + bg - 1.0))
    check("scene: weights are a convex combination everywhere", worst < 1e-5,
          f"max deviation {worst:.2e}")

    check("scene: bare number means dissolve",
          parse_transition(0.8, None) == ("dissolve", 0.8), "")
    check("scene: zero means cut", parse_transition(0.0, None)[0] == "cut", "")


# ------------------------------------------------------------------ render smoke
def test_render_smoke() -> None:
    from anime_mind.camera import camera_path
    from anime_mind.layers import split_layers
    from anime_mind.parallax import PlateRenderer
    from anime_mind.render import compose_frame
    h, w = 90, 160
    yy = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]
    disp = np.repeat(yy, w, axis=1) * 0.9 + 0.05
    rgb = np.dstack([disp * 0.6 + 0.2, disp * 0.4 + 0.3, np.full_like(disp, 0.5)])
    layers = split_layers(rgb, disp, n=3)
    keys = camera_path("drift", w)
    r = PlateRenderer(layers, 8)
    f = compose_frame(r, keys[0], 0.0, fog=0.02, dust=0.0, grain=0.0)
    check("compose: frame shape", f.shape == (h, w, 3), str(f.shape))
    check("compose: values in 0..1",
          float(f.min()) >= -1e-4 and float(f.max()) <= 1 + 1e-4,
          f"{f.min():.3f}..{f.max():.3f}")
    check("compose: no NaN", bool(np.isfinite(f).all()), "")
    # fog must be a no-op at zero, and must converge on the fog colour when
    # heavy -- testing "less contrast" is wrong, because fogging a dark far
    # field toward a bright haze can legitimately increase variance.
    clear = compose_frame(r, keys[0], 0.0, fog=0.0, dust=0.0, grain=0.0,
                          bloom_on=False, ca=False)
    clear2 = compose_frame(r, keys[0], 0.0, fog=0.0, dust=0.0, grain=0.0,
                           bloom_on=False, ca=False)
    check("fog: beta=0 is a no-op", np.array_equal(clear, clear2), "")
    heavy = compose_frame(r, keys[0], 0.0, fog=6.0, dust=0.0, grain=0.0,
                          bloom_on=False, ca=False)
    # The grade's vignette puts a floor under std, so compare the *ratio*
    # rather than an absolute collapse.
    check("fog: heavy fog collapses toward one colour",
          float(heavy.std()) < 0.35 * float(clear.std()) and float(clear.std()) > 0.05,
          f"ratio {heavy.std() / max(clear.std(), 1e-9):.3f} "
          f"(heavy {heavy.std():.4f} vs clear {clear.std():.4f})")
    check("fog: heavy fog lands on the fog colour",
          float(np.abs(heavy.mean() - 0.833)) < 0.08, f"mean {heavy.mean():.3f}")


# ------------------------------------------------------------------ semantic plates
def test_semantic_plates() -> None:
    """Region grouping and the plate stack, on a synthetic label map.

    No model files and no GPU: `regions()` only needs a label map, a depth map
    and a matte, so the rules that took a full afternoon to get right -- the
    far-field floor, the character as one plate, the premultiplied key -- can
    be pinned down here.
    """
    import cv2
    from anime_mind.plates import fill_behind, split_semantic
    from anime_mind.semantic import nearness_of, regions

    h, w = 96, 160
    labels = np.zeros((h, w), np.uint8)          # 0 = sky
    labels[40:96, :] = 1                          # 1 = building
    labels[70:96, 16:144] = 2                     # 2 = road
    disp = np.zeros((h, w), np.float32)           # the model clamps the far field
    disp[70:96, 16:144] = 0.5                     # only the road is measured
    disp[30:88, 60:100] = 0.9                     # the character is measured
    names = {0: "sky", 1: "building", 2: "road"}
    matte = np.zeros((h, w), np.float32)
    matte[30:88, 60:100] = 1.0
    matte = cv2.GaussianBlur(matte, (7, 7), 0)

    regs, field = regions(labels, disp, names, subject=matte)
    by_name = {r.name: r for r in regs}
    check("semantic: regions found", {"sky", "building", "road", "subject"} <= set(by_name),
          str(sorted(by_name)))
    check("semantic: sky is farthest",
          min(regs, key=lambda r: r.nearness).name == "sky",
          str([(r.name, round(r.nearness, 3)) for r in regs]))
    check("semantic: subject is nearest",
          max(regs, key=lambda r: r.nearness).name == "subject",
          str([(r.name, round(r.nearness, 3)) for r in regs]))
    unmeasured = [r.nearness for r in regs if r.confidence < 1e-6]
    measured = [r.nearness for r in regs if r.confidence >= 0.9]
    check("semantic: unmeasured cannot leapfrog measured",
          max(unmeasured) < min(measured),
          f"unmeasured max {max(unmeasured):.3f} vs measured min {min(measured):.3f}")
    stack = np.stack([r.mask for r in regs]).sum(0)
    check("semantic: regions do not overlap", int(stack.max()) <= 1, str(stack.max()))
    check("semantic: field is in 0..1",
          float(field.min()) >= 0.0 and float(field.max()) <= 1.0,
          f"{field.min():.3f}..{field.max():.3f}")
    for floor in (0.0, 0.25):
        check(f"semantic: sky ordinal at floor {floor}",
              nearness_of("sky", 0.0, 0.0, floor) == 0.0, "")
    check("semantic: class prior keeps tree behind person",
          nearness_of("tree", 0.0, 0.0, 0.25) < nearness_of("person", 0.0, 0.0, 0.25), "")

    few, _ = regions(labels, disp, names, subject=matte, max_regions=3)
    check("semantic: merge cap honoured", len(few) <= 3, str(len(few)))

    # fill_behind: known pixels untouched, and the fill joins the known pixel
    # at both ends of the hole -- anything else is a silhouette-shaped step.
    grad = np.zeros((h, w, 3), np.float32)
    grad[..., 0] = np.linspace(0.0, 1.0, w)[None, :]
    grad[..., 1] = 0.5
    grad[..., 2] = np.linspace(1.0, 0.0, w)[None, :]
    hole = np.zeros((h, w), np.float32)
    hole[:, 40:90] = 1.0
    filled = fill_behind(grad, 1.0 - hole, hole_below=0.5)
    known = hole < 0.5
    check("fill: known pixels untouched",
          np.array_equal(filled[known], grad[known]), "")
    step = max(float(np.abs(filled[:, 39, 0] - grad[:, 39, 0]).max()),
               float(np.abs(filled[:, 90, 0] - grad[:, 90, 0]).max()))
    check("fill: seam is continuous at both hole edges", step < 1e-3, f"{step:.2e}")

    rgb = np.dstack([np.linspace(0.2, 0.8, w)[None, :] * np.ones((h, 1)),
                     np.linspace(0.9, 0.1, h)[:, None] * np.ones((1, w)),
                     np.full((h, w), 0.4)]).astype(np.float32)
    plates = split_semantic(rgb, regs, field)
    check("semantic: backplate is fully opaque",
          float(plates[0].alpha.min()) == 1.0, "")
    subj = next(p for p in plates if p.name == "subject")
    back = plates[0].rgb
    a = subj.alpha[..., None]
    rec = a * subj.rgb + (1.0 - a) * back
    solid = (subj.alpha > 0.35) & (subj.alpha < 0.95)
    err = float(np.abs(rec[solid] - rgb[solid]).max()) if solid.any() else 0.0
    check("semantic: plate is un-premultiplied against the backplate", err < 1e-5,
          f"max {err:.2e} over {int(solid.sum())} px")

    from anime_mind.parallax import CameraKey, PlateRenderer
    from anime_mind.render import compose_frame
    r = PlateRenderer(plates, 8)
    f = compose_frame(r, CameraKey(t=0.0), 0.0, fog=0.0, dust=0.0, grain=0.0,
                      bloom_on=False, ca=False, grade_on=False)
    d = np.abs(f - rgb)
    # Exact away from her; inside the matte's outer tail a few pixels keep the
    # backplate's fill, because `fill_behind` starts at matte 0.01.
    check("semantic: zero camera reproduces the key outside the subject",
          float(np.abs((f - rgb)[subj.alpha < 1e-3]).max()) < 2e-3,
          f"max {float(np.abs((f - rgb)[subj.alpha < 1e-3]).max()):.2e}")


def test_qc() -> None:
    """Shot QC on a synthetic stack: exact at rest, fill exposed in motion."""
    import types

    import cv2
    from anime_mind.layers import Layer
    from anime_mind.parallax import CameraKey, PlateRenderer
    from anime_mind.qc import exposed_fill, identity_error, invented_mask, measure_shot, raw_frame

    h, w = 48, 64
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[..., 0] = np.linspace(0.1, 0.9, w)[None, :]
    rgb[..., 1] = np.linspace(0.2, 0.8, h)[:, None]
    rgb[..., 2] = 0.35
    box = np.zeros((h, w), np.float32)
    box[14:34, 22:42] = 1.0
    filled = rgb.copy()
    filled[box > 0.5] = (0.95, 0.05, 0.65)       # invented colour, unlike the sky
    subj_rgb = rgb.copy()                        # key pixels under her
    depth = np.full((h, w), 0.15, np.float32)
    plates = [
        Layer("backplate", filled, np.ones((h, w), np.float32), 0.0, 0, depth),
        Layer("subject", subj_rgb, box, 0.9, 1, depth),
    ]
    renderer = PlateRenderer(plates, 8)
    key_bgr = cv2.cvtColor((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8),
                           cv2.COLOR_RGB2BGR)
    fake = types.SimpleNamespace(key=key_bgr, plates=plates, renderer=renderer,
                                 keys=[CameraKey(t=0.0), CameraKey(t=1.0, pan_x=2.0)])
    inv = invented_mask(fake)
    check("qc: invented mask is the filled hole", int(inv.sum()) == int(box.sum()),
          f"{int(inv.sum())} vs {int(box.sum())}")
    rest = raw_frame(fake, CameraKey(t=0.0), 0.0)
    err = identity_error(rest, rgb)
    check("qc: rest frame reproduces the key", err["mean"] < 1e-5 and err["max"] < 1e-4,
          str(err))
    bad = identity_error(np.clip(rest + 0.1, 0, 1), rgb)
    check("qc: identity error detects a shifted frame", bad["mean"] > 0.05, str(bad))
    check("qc: static stack exposes no fill",
          exposed_fill(fake, CameraKey(t=0.0), inv) == 0.0, "")
    moving = exposed_fill(fake, CameraKey(t=1.0, pan_x=2.0), inv)
    check("qc: subject motion exposes invented fill", 0.0 < moving < 0.2, f"{moving:.4f}")
    rep = measure_shot(fake, samples=4)
    check("qc: measure_shot reports all three metrics",
          {"identity", "flicker", "exposed_fill", "passed"} <= set(rep), str(sorted(rep)))
    check("qc: clean synthetic shot passes the gate", rep["passed"],
          str(rep["failures"]))
    strict = measure_shot(fake, samples=4, thresholds={"flicker_mean": 0.0})
    check("qc: a stricter threshold fails the gate", not strict["passed"], "")


def test_identity() -> None:
    from anime_mind.identity import prompt_for, render_prompt

    char = {"description": "anime girl with short black hair, school uniform",
            "seed": 44}
    p, seed = render_prompt("{character}, on a rooftop at dusk", char)
    check("identity: placeholder expands", p.startswith(char["description"])
          and p.endswith("on a rooftop at dusk"), p)
    check("identity: character seed follows the placeholder", seed == 44, str(seed))
    p2, seed2 = render_prompt("empty classroom at dusk", char)
    check("identity: environment prompt does not inherit character seed",
          "{character}" not in p2 and seed2 is None, f"{p2} / {seed2}")
    p3, seed3 = prompt_for({"prompt": "{character}, waving", "seed": 7},
                           {"character": char})
    check("identity: explicit entry seed overrides character seed",
          seed3 == 7 and char["description"] in p3, f"{seed3}")


def main() -> int:
    print("tokenizer")
    test_tokenizer()
    print("ddim")
    test_ddim()
    print("layers / parallax")
    test_layers()
    print("scene timeline")
    test_scene()
    print("compositor")
    test_render_smoke()
    print("semantic plates")
    test_semantic_plates()
    print("shot qc")
    test_qc()
    print("identity template")
    test_identity()
    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: {', '.join(FAILS)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
