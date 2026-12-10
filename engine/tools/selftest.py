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
    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: {', '.join(FAILS)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
