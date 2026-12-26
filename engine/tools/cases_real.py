"""Real-model integration cases: the installed E:\\am stack, end to end.

These load the ONNX sessions, read the generated keys and build real shots.
Run with ``python engine/tools/testcases.py --real``. Anything that needs a
missing file raises Skip, so the synthetic gate stays usable on a clean clone.
Model sessions are cached across cases: the first case pays DirectML warm-up,
not every case.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

from testcases import (ENGINE, GEN_DIR, MODEL_ROOT, RANDOM_DIR, REPO, Skip,
                       WORK_ROOT, case, need)

_CACHE: dict = {}
KEY_SHEET = os.path.join(ENGINE, "examples", "keys_example.json")
SCENE_EXAMPLE = os.path.join(ENGINE, "examples", "scene_example.json")

REQUIRED = {
    "depth": r"E:\am\models\depth-anything-v2-small\onnx\model_fp16.onnx",
    "sdxl_text": r"E:\am\models\anything-v5-int8-onnx\text_encoder\model.onnx",
    "sd_unet": r"E:\am\models\anything-v5-int8-onnx\unet\model.onnx",
    "sd_vae": r"E:\am\models\anything-v5-int8-onnx\vae_decoder\model.onnx",
    "matte": r"E:\am\models\anime-seg\isnetis.onnx",
    "seg": r"E:\am\models\segformer-ade-b0\onnx\model_fp16.onnx",
    "esrgan": r"E:\am\models\realesrgan_anime6b.onnx",
    "rife": r"E:\am\models\rife_v425lite.onnx",
}


def _lazy(name, factory):
    if name not in _CACHE:
        _CACHE[name] = factory()
    return _CACHE[name]


def _need_files(*paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise Skip("missing: " + ", ".join(missing))


def _key(name="sc_rooftop.png"):
    p = os.path.join(GEN_DIR, name)
    _need_files(p)
    return p


def _read(name="sc_rooftop.png"):
    img = cv2.imread(_key(name), cv2.IMREAD_COLOR)
    need(img is not None, f"cannot read {name}")
    return img


def _depth():
    from anime_mind.onnx_depth import DepthEstimator

    def make():
        _need_files(REQUIRED["depth"])
        return DepthEstimator()
    return _lazy("depth", make)


def _matte():
    from anime_mind.matte import AnimeMatte

    def make():
        _need_files(REQUIRED["matte"])
        return AnimeMatte()
    return _lazy("matte", make)


def _upscaler():
    from anime_mind.upscale import RealESRGAN

    def make():
        _need_files(REQUIRED["esrgan"])
        return RealESRGAN(tile=256)
    return _lazy("upscaler", make)


def _seg():
    from anime_mind.semantic import SegFormer

    def make():
        _need_files(REQUIRED["seg"])
        return SegFormer()
    return _lazy("seg", make)


def _sd():
    from anime_mind.sd15 import SD15

    def make():
        _need_files(REQUIRED["sdxl_text"], REQUIRED["sd_unet"], REQUIRED["sd_vae"])
        return SD15()
    return _lazy("sd", make)


def _rife():
    from anime_mind.interp import RIFE

    def make():
        _need_files(REQUIRED["rife"])
        return RIFE()
    return _lazy("rife", make)


def _prepared():
    """Rooftop key at 1280x720, with and without Real-ESRGAN enrichment."""
    if "prepared" not in _CACHE:
        from anime_mind.shot import prepare_key
        path = _key("sc_rooftop.png")
        raw = cv2.imread(path, cv2.IMREAD_COLOR)
        key, info, plain = prepare_key(path, (1280, 720), _upscaler(), sharpen=0.35)
        _CACHE["prepared"] = {"raw": raw, "key": key, "info": info, "plain": plain}
    return _CACHE["prepared"]


def _raw_matte():
    if "matte_raw" not in _CACHE:
        plain = _prepared()["plain"]
        _CACHE["matte_raw"] = _matte()(plain)
    return _CACHE["matte_raw"]


def _enh_matte():
    if "matte_enh" not in _CACHE:
        key = _prepared()["key"]
        _CACHE["matte_enh"] = _matte()(key)
    return _CACHE["matte_enh"]


# ----------------------------------------------------------------------- assets
@case("real-assets", "all required ONNX files are installed and sized", real=True)
def _(d):
    sizes = {}
    for name, p in REQUIRED.items():
        need(os.path.exists(p), f"missing {name}: {p}")
        sizes[name] = os.path.getsize(p)
        need(sizes[name] > 100_000, f"{name} suspiciously small: {sizes[name]}")
    total = sum(sizes.values())
    # The eight required graphs are ~475 MB. Extra downloaded files (the VAE
    # encoder, duplicate exports) live beside them and are not required to run.
    need(total > 450_000_000, f"total {total / 1e6:.1f} MB is below the expected stack")
    return f"{len(sizes)} required graphs, {total / 1e6:.1f} MB"


@case("real-assets", "runtime has DirectML and the pinned library families", real=True)
def _(d):
    import onnxruntime as ort
    prov = ort.get_available_providers()
    need("DmlExecutionProvider" in prov, f"providers: {prov}")
    need("CPUExecutionProvider" in prov, f"providers: {prov}")
    need(int(ort.__version__.split(".")[0]) >= 1, ort.__version__)
    return f"ort {ort.__version__}, numpy {np.__version__}, cv2 {cv2.__version__}"


@case("real-assets", "the four generated keys and their manifest are present", real=True)
def _(d):
    names = ["sc_road.png", "sc_station.png", "sc_classroom.png", "sc_rooftop.png"]
    for n in names:
        im = _read(n)
        need(im.shape == (448, 768, 3), f"{n}: {im.shape}")
        need(float(im.std()) > 10.0, f"{n} is nearly flat")
    man = json.load(open(os.path.join(GEN_DIR, "keys.json"), encoding="utf-8"))
    need(len(man) == 4 and [m["seed"] for m in man] == [11, 22, 33, 44],
         f"seeds {[m.get('seed') for m in man]}")
    need([m["file"] for m in man] == names, "manifest order differs")
    need(all("DmlExecutionProvider" in m.get("providers", []) for m in man), "not on DML")
    return f"4 keys, seeds {[m['seed'] for m in man]}"


@case("real-assets", "keys_example.json resolves to the recorded prompts and seeds", real=True)
def _(d):
    from anime_mind.identity import prompt_for
    sheet = json.load(open(KEY_SHEET, encoding="utf-8"))
    man = json.load(open(os.path.join(GEN_DIR, "keys.json"), encoding="utf-8"))
    need(len(sheet["keys"]) == 4, str(len(sheet["keys"])))
    by_file = {m["file"]: m for m in man}
    for entry in sheet["keys"]:
        prompt, seed = prompt_for(entry, sheet)
        rec = by_file[entry["file"]]
        need(prompt == rec["prompt"], f"{entry['file']} prompt drift")
        need(seed == rec["seed"], f"{entry['file']} seed {seed} != {rec['seed']}")
    rooftop, _ = prompt_for(sheet["keys"][3], sheet)
    need(sheet["character"]["description"] in rooftop and "{character}" not in rooftop,
         "rooftop prompt was not expanded")
    return "prompts and seeds match"


@case("real-assets", "scene_example.json describes the 19.5 s four-shot scene", real=True)
def _(d):
    from anime_mind.scene import layout
    from anime_mind.shot import Shot
    spec = json.load(open(SCENE_EXAMPLE, encoding="utf-8"))
    need(tuple(spec["size"]) == (1280, 720) and spec["fps"] == 24, "format")
    for entry in spec["shots"]:
        need(os.path.exists(entry["image"]), f"missing {entry['image']}")
    stubs = [Shot(e["image"], seconds=float(e["seconds"]),
                  transition_in=e.get("transition")) for e in spec["shots"]]
    plan = layout(stubs, spec.get("transition"))
    need(abs(plan["total"] - 19.5) < 1e-9, f"total {plan['total']}")
    need([k for k, _ in plan["transitions"]] == ["dip", "cut", "dip"],
         str(plan["transitions"]))
    return f"{len(stubs)} shots, total {plan['total']}s"


@case("real-assets", "the random test case key and scene spec are intact", real=True)
def _(d):
    _need_files(os.path.join(RANDOM_DIR, "rand_39861.png"))
    im = cv2.imread(os.path.join(RANDOM_DIR, "rand_39861.png"), cv2.IMREAD_COLOR)
    need(im is not None and im.shape == (448, 768, 3), f"shape {None if im is None else im.shape}")
    case_txt = open(os.path.join(RANDOM_DIR, "case.txt"), encoding="utf-8").read()
    need("39861" in case_txt and "white flowers" in case_txt, case_txt[:80])
    scene = json.load(open(os.path.join(RANDOM_DIR, "scene.json"), encoding="utf-8"))
    need(len(scene["shots"]) == 1 and scene["shots"][0]["seconds"] == 4.0, "scene spec")
    return "rand_39861 768x448, 4.0s scene"


@case("real-assets", "the CLIP tokenizer gives canonical ids and round-trips text", real=True)
def _(d):
    from anime_mind.clip_bpe import CLIPBPE
    root = os.path.join(MODEL_ROOT, "anything-v5-int8-onnx", "tokenizer")
    _need_files(os.path.join(root, "vocab.json"), os.path.join(root, "merges.txt"))
    tok = CLIPBPE(os.path.join(root, "vocab.json"), os.path.join(root, "merges.txt"))
    need(len(tok.encoder) == 49408 and (tok.bos, tok.eos) == (49406, 49407), "vocab")
    ids = tok.encode("a photo of a cat")
    need(ids[:ids.index(tok.eos) + 1] == [49406, 320, 1125, 539, 320, 2368, 49407],
         str(ids[:10]))
    need(len(ids) == 77 and ids[-1] == tok.eos, "padding")
    need(tok.decode(tok.encode("best quality")) == "best quality", "round-trip")
    need(tok.decode(tok.encode("sunset soft rain")) == "sunset soft rain", "word round-trip")
    # Punctuation is encoded as its own </w>-terminated token, so decode()
    # canonicalises "sunset," to "sunset ," -- expected CLIP BPE behaviour.
    need(tok.decode(tok.encode("sunset, soft rain!")) == "sunset , soft rain !",
         repr(tok.decode(tok.encode("sunset, soft rain!"))))
    a = tok.encode("sunset over a hill")
    b = tok.encode("empty classroom")
    need(a != b, "two prompts encoded identically")
    return "49408 vocab, 77 tokens, round-trip"


# ----------------------------------------------------------------------- models
@case("real-models", "DDIM(26) reproduces the schedule used for the keys", real=True)
def _(d):
    from anime_mind.sd15 import DDIM
    s = DDIM(26)
    need(len(s.timesteps) == 26 and int(s.timesteps[0]) == 999 and int(s.timesteps[-1]) == 0,
         str(s.timesteps))
    need(all(int(a) > int(b) for a, b in zip(s.timesteps, s.timesteps[1:])), "not descending")
    need(abs(float(s.alphas_cumprod[0]) - 0.99915) < 0.001, str(s.alphas_cumprod[0]))
    return "26 steps, 999..0"


@case("real-models", "SD15 text encoder is deterministic and prompt-sensitive", real=True)
def _(d):
    sd = _sd()
    a = sd.encode("a quiet rooftop at dusk")
    b = sd.encode("a quiet rooftop at dusk")
    c = sd.encode("an empty classroom at dawn")
    need(np.array_equal(a, b), "same prompt gave different embeddings")
    need(a.shape[0] == 1 and a.shape[1] == 77 and a.ndim == 3, f"shape {a.shape}")
    diff = float(np.abs(a - c).mean())
    need(diff > 0.01, f"prompts differ by only {diff:.4f}")
    need(a.dtype == np.float32 and np.isfinite(a).all(), "dtype/finite")
    return f"shape {tuple(a.shape)}, mean |diff| {diff:.3f}"


@case("real-models", "SD15 rejects sizes not divisible by 64 before sampling", real=True)
def _(d):
    sd = _sd()
    try:
        sd.txt2img("x", steps=1, cfg=1.0, size=(768, 432), seed=0)
    except ValueError as exc:
        need("multiple of 64" in str(exc), str(exc))
        return "ValueError"
    raise AssertionError("768x432 was accepted")


@case("real-models", "SD15 1-step sampling is deterministic and seed-sensitive", real=True)
def _(d):
    sd = _sd()
    a, sa = sd.txt2img("a quiet rooftop", negative="", steps=1, cfg=1.0,
                       size=64, seed=123)
    b, _ = sd.txt2img("a quiet rooftop", negative="", steps=1, cfg=1.0,
                      size=64, seed=123)
    c, _ = sd.txt2img("a quiet rooftop", negative="", steps=1, cfg=1.0,
                      size=64, seed=124)
    need(a.shape == (64, 64, 3) and a.dtype == np.uint8, f"{a.shape} {a.dtype}")
    need(np.array_equal(a, b), "same seed produced different pixels")
    need(not np.array_equal(a, c), "different seeds produced identical pixels")
    need(sa["size"] == [64, 64] and sa["steps"] == 1 and sa["seed"] == 123, str(sa))
    need(sa["unet_s"] >= 0 and sa["vae_s"] >= 0, "stats")
    return f"64x64, total {sa['total_s']}s, {sa['providers'][0]}"


@case("real-models", "SD15 CFG and non-CFG branches both produce valid images", real=True)
def _(d):
    sd = _sd()
    a, sa = sd.txt2img("a quiet rooftop", negative="lowres, blurry", steps=1, cfg=2.0,
                       size=64, seed=5)
    b, sb = sd.txt2img("a quiet rooftop", negative="", steps=1, cfg=1.0,
                       size=64, seed=5)
    need(a.shape == (64, 64, 3) and b.shape == (64, 64, 3), "shapes")
    need(np.isfinite(a).all() and np.isfinite(b).all(), "non-finite pixels")
    need(not np.array_equal(a, b), "CFG branch matched non-CFG branch")
    need(sa["cfg"] == 2.0 and sb["cfg"] == 1.0, "cfg stats")
    return f"cfg2 total {sa['total_s']}s / cfg1 {sb['total_s']}s"


@case("real-models", "Depth Anything returns a bounded inverse-depth map", real=True)
def _(d):
    img = _read("sc_rooftop.png")
    dep = _depth()
    res = dep.infer(img)
    need(res.disp.shape == img.shape[:2], f"{res.disp.shape} vs {img.shape[:2]}")
    need(np.isfinite(res.disp).all(), "non-finite depth")
    need(float(res.disp.min()) >= 0.0 and float(res.disp.max()) <= 1.0, "range")
    need(np.allclose(res.z, 1.0 - res.disp), "z is not 1 - disp")
    nh, nw = res.input_hw
    need(nh % 14 == 0 and nw % 14 == 0, f"input_hw {res.input_hw} not /14")
    need(abs(nh / nw - 448 / 768) < 0.04, f"aspect {nh}/{nw}")
    return f"input {nw}x{nh}, zero {float((res.disp < 1e-6).mean()) * 100:.1f}%"


@case("real-models", "Depth Anything is deterministic on the same key", real=True)
def _(d):
    img = _read("sc_classroom.png")
    dep = _depth()
    a = dep.infer(img).disp
    b = dep.infer(img).disp
    diff = float(np.abs(a - b).max())
    need(diff < 1e-5, f"max diff {diff:.2e}")
    return f"max diff {diff:.1e}"


@case("real-models", "Real-ESRGAN tiled upscale has no seams and matches the whole-image upscale", real=True)
def _(d):
    from anime_mind.upscale import RealESRGAN
    up = _upscaler()
    # A synthetic key-like drawing (gradient, flat colour block, soft ring).
    # Uniform random noise is out of distribution for an anime upscaler and
    # makes tile-vs-whole means diverge for reasons unrelated to seams.
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    rgb = np.dstack([xx / 63.0, yy / 63.0,
                     0.25 + 0.5 * (xx + yy) / 126.0]).astype(np.float32)
    rgb[20:44, 24:40] = (0.9, 0.2, 0.2)
    cv2.circle(rgb, (32, 32), 14, (0.9, 0.9, 0.9), 2)
    whole = up.upscale(rgb)
    old = (up.tile, up.overlap)
    up.tile, up.overlap = 32, 8
    try:
        tiled = up.upscale(rgb)
    finally:
        up.tile, up.overlap = old
    need(whole.shape == (256, 256, 3) and tiled.shape == whole.shape, str(tiled.shape))
    need(float(whole.min()) >= 0 and float(whole.max()) <= 1, "range")
    diff = float(np.abs(whole - tiled).mean())
    # 32 px tiles are the worst case for receptive-field truncation; production
    # uses 256 px tiles. The check is that tiling has no seams or brightness
    # drift, not bit-identical output. A tile-edge leak shifts the mean by ~2.5 %.
    need(diff < 0.02, f"tiling mean diff {diff:.4f}")
    shift = abs(float(whole.mean()) - float(tiled.mean()))
    need(shift < 0.005, f"tile brightness shifted {shift:.4f}")
    # Exercise a non-square multi-tile frame at the production tile size too.
    yy2, xx2 = np.mgrid[0:100, 0:300].astype(np.float32)
    big = np.dstack([xx2 / 299.0, yy2 / 99.0, np.full((100, 300), 0.5, np.float32)])
    up.tile, up.overlap = 128, 16
    try:
        t = up.upscale(big)
        w = RealESRGAN(tile=100000, overlap=16).upscale(big)
    finally:
        up.tile, up.overlap = old
    diff2 = float(np.abs(t - w).mean())
    need(t.shape == (400, 1200, 3), str(t.shape))
    need(diff2 < 0.01, f"128 px tile diff on smooth frame {diff2:.4f}")
    return f"64->256 tiles diff {diff:.4f}, shift {shift:.1e}; 100x300 diff {diff2:.4f}"


@case("real-models", "RIFE maps identical frames to themselves", real=True)
def _(d):
    rife = _rife()
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    frame = np.dstack([xx / 63.0, yy / 63.0, np.full((64, 64), 0.4, np.float32)])
    out = rife.between(frame, frame, 0.5)
    need(out.shape == (64, 64, 3) and out.dtype == np.float32, f"{out.shape} {out.dtype}")
    need(float(out.min()) >= 0.0 and float(out.max()) <= 1.0, "range")
    err = float(np.abs(out - frame).mean())
    need(err < 0.02, f"identity mean abs err {err:.4f}")
    return f"identity err {err:.4f}"


@case("real-models", "RIFE interpolates between two different frames", real=True)
def _(d):
    rife = _rife()
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    a = np.dstack([xx / 63.0, yy / 63.0, np.full((64, 64), 0.3, np.float32)])
    b = np.dstack([(63 - xx) / 63.0, yy / 63.0, np.full((64, 64), 0.7, np.float32)])
    out = rife.between(a, b, 0.5)
    need(out.shape == (64, 64, 3), str(out.shape))
    need(float(out.min()) >= 0.0 and float(out.max()) <= 1.0, "range")
    need(float(np.abs(out - a).mean()) > 0.02, "midpoint equals first frame")
    need(float(np.abs(out - b).mean()) > 0.02, "midpoint equals second frame")
    return f"diff to a {float(np.abs(out - a).mean()):.3f}"


# --------------------------------------------------------------------- pipeline
@case("real-pipeline", "prepare_key returns the plain key when upscaling is off", real=True)
def _(d):
    from anime_mind.shot import prepare_key
    path = _key("sc_rooftop.png")
    raw = cv2.imread(path, cv2.IMREAD_COLOR)
    key, info, matte_key = prepare_key(path, (1280, 720), None, sharpen=0.35)
    need(key.shape == (720, 1280, 3) and matte_key.shape == key.shape, "shape")
    need(np.array_equal(key, matte_key), "matte_key differs from key without upscale")
    need(info["from_hw"] == [448, 768] and info["to_hw"] == [720, 1280], str(info))
    need("supersampled_hw" not in info, str(info))
    ref = cv2.resize(raw, (1280, 720), interpolation=cv2.INTER_CUBIC)  # not the same fit path
    need(ref.shape == key.shape, "helper")
    return "key == matte_key"


@case("real-pipeline", "prepare_key keeps matte_key plain while the delivery key is enhanced", real=True)
def _(d):
    from anime_mind.image_ops import fit
    p = _prepared()
    raw = p["raw"]
    plain_ref = fit(raw, (1280, 720), mode="cover")
    need(np.array_equal(p["plain"], plain_ref), "matte_key is not the plain cover fit")
    need(np.array_equal(p["key"], p["plain"]) is False, "enhanced key equals plain key")
    need(p["info"]["supersampled_hw"] == [448 * 4, 768 * 4], str(p["info"]))
    need(p["key"].shape == (720, 1280, 3), str(p["key"].shape))
    diff = float(np.abs(p["key"].astype(np.float32) - p["plain"].astype(np.float32)).mean())
    need(diff > 0.5, f"enhancement changed pixels by only {diff:.2f}/255")
    return f"plain vs enhanced mean diff {diff:.1f}/255"


@case("real-pipeline", "ISNet on the plain key yields a clean 15-35 % matte", real=True)
def _(d):
    m = _raw_matte()
    plain = _prepared()["plain"]
    need(m.shape == plain.shape[:2] and m.dtype == np.float32, f"{m.shape} {m.dtype}")
    need(float(m.min()) >= 0.0 and float(m.max()) <= 1.0, "range")
    cov = float((m > 0.5).mean())
    need(0.15 <= cov <= 0.35, f"raw-key coverage {cov * 100:.2f}% outside 15-35%")
    again = _matte()(plain)
    need(float(np.abs(again - m).max()) < 1e-5, "matte not deterministic")
    return f"coverage {cov * 100:.2f}%"


@case("real-pipeline", "ISNet on the sharpened ESRGAN key leaks far more coverage", real=True)
def _(d):
    raw_cov = float((_raw_matte() > 0.5).mean())
    enh_cov = float((_enh_matte() > 0.5).mean())
    need(enh_cov > raw_cov + 0.10,
         f"enhanced {enh_cov * 100:.2f}% not clearly above plain {raw_cov * 100:.2f}%")
    need(enh_cov > 0.45, f"enhanced coverage {enh_cov * 100:.2f}% below the documented leak")
    return f"plain {raw_cov * 100:.2f}% -> enhanced {enh_cov * 100:.2f}%"


@case("real-pipeline", "SegFormer labels the delivery key with valid ADE20K classes", real=True)
def _(d):
    seg = _seg()
    key = _prepared()["key"]
    lab = seg(key)
    need(lab.shape == key.shape[:2] and lab.dtype == np.uint8, f"{lab.shape} {lab.dtype}")
    uniq = np.unique(lab)
    need(2 <= len(uniq) <= 150, f"{len(uniq)} classes")
    need(all(int(u) in seg.labels for u in uniq), "label id outside id2label")
    lab2 = seg(key)
    # fp16 DirectML inference can differ in a few tie pixels; compare agreement.
    agree = float((lab == lab2).mean())
    need(agree > 0.995, f"segmentation agreement {agree:.4f}")
    names = sorted({seg.labels[int(u)] for u in uniq})
    return f"{len(uniq)} classes, agreement {agree:.4f}, e.g. {', '.join(names[:4])}"


def _rooftop_shot():
    if "shot_rooftop" not in _CACHE:
        from anime_mind.shot import Shot
        s = Shot(_key("sc_rooftop.png"), size=(1280, 720), seconds=4.5,
                 camera="tilt", amp=0.7, plates="semantic", matte=True,
                 sharpen=0.35, fog=0.02, dust=0.25, grain=0.014)
        s.build(depth=_depth(), up=_upscaler(), matte=_matte(), seg=_seg())
        _CACHE["shot_rooftop"] = s
    return _CACHE["shot_rooftop"]


@case("real-pipeline", "rooftop Shot.build yields five plates with the subject nearest", real=True)
def _(d):
    s = _rooftop_shot()
    names = [p.name for p in s.plates]
    need(names[0] == "backplate" and names[-1] == "subject", str(names))
    need(len(s.plates) == 5, f"{len(s.plates)} plates: {names}")
    m = s.stats.get("matte") or {}
    need(m.get("used") is True and 0.15 <= m["coverage"] <= 0.35, str(m))
    regs = s.stats["seg"]["regions"]
    need(len(regs) >= 3 and any(r["name"] == "subject" for r in regs), str(regs))
    need(len(s.renderer.pads_rgb) == len(s.plates), "renderer plate count")
    need(s.stats["margin_px"] > 8 and s.key.shape == (720, 1280, 3), "build stats")
    return f"{len(s.plates)} plates {names}, subject {m['coverage'] * 100:.1f}%"


@case("real-pipeline", "rooftop Shot passes the QC gate", real=True)
def _(d):
    from anime_mind.qc import measure_shot
    s = _rooftop_shot()
    rep = measure_shot(s, samples=24)
    need(rep["passed"], str(rep["failures"]))
    need(rep["identity"]["mean"] < 0.005 and rep["identity"]["hot_frac"] < 0.005,
         str(rep["identity"]))
    need(rep["flicker"]["max"] < 0.020 and rep["exposed_fill"]["max"] < 0.050, str(rep))
    return (f"identity {rep['identity']['mean']:.5f} hot {rep['identity']['hot_frac']:.5f} "
            f"flicker {rep['flicker']['mean']:.4f}/{rep['flicker']['max']:.4f} "
            f"exposed {rep['exposed_fill']['max']:.4f}")


@case("real-pipeline", "rooftop with --no-matte falls back to environment plates and passes QC", real=True)
def _(d):
    from anime_mind.qc import measure_shot
    from anime_mind.shot import Shot
    s = Shot(_key("sc_rooftop.png"), size=(1280, 720), seconds=3.0,
             camera="push", amp=0.6, plates="semantic", matte=False)
    s.build(depth=_depth(), up=_upscaler(), matte=_matte(), seg=_seg())
    names = [p.name for p in s.plates]
    # Shot.__init__ seeds stats["matte"] with the boolean flag; only a build
    # with matte=True replaces it with the measurement dict.
    need(s.stats.get("matte") is False, f"matte stats when matte=False: {s.stats.get('matte')!r}")
    need("subject" not in names and names[0] == "backplate", str(names))
    need(len(s.plates) >= 2, str(names))
    rep = measure_shot(s, samples=12)
    need(rep["passed"], str(rep["failures"]))
    return f"{len(names)} plates, identity {rep['identity']['mean']:.5f}"


@case("real-pipeline", "depth-band fallback builds a road shot and passes QC", real=True)
def _(d):
    from anime_mind.qc import measure_shot
    from anime_mind.shot import Shot
    s = Shot(_key("sc_road.png"), size=(1280, 720), seconds=3.0,
             camera="drift", amp=0.8, layers=4, plates="depth", matte=True)
    s.build(depth=_depth(), up=_upscaler(), matte=_matte(), seg=_seg())
    names = [p.name for p in s.plates]
    need("seg" not in s.stats, "segmentation ran in depth mode")
    need(names[0] == "back" and 2 <= len(names) <= 5, str(names))
    need(np.all(s.plates[0].alpha == 1.0), "depth backplate not opaque")
    rep = measure_shot(s, samples=12)
    need(rep["passed"], str(rep["failures"]))
    return f"{len(names)} bands {names}, identity {rep['identity']['mean']:.5f}"


@case("real-pipeline", "an environment key with matte enabled has no subject plate and passes QC", real=True)
def _(d):
    from anime_mind.qc import measure_shot
    from anime_mind.shot import Shot
    s = Shot(_key("sc_classroom.png"), size=(1280, 720), seconds=3.0,
             camera="push", amp=0.5, plates="semantic", matte=True)
    s.build(depth=_depth(), up=_upscaler(), matte=_matte(), seg=_seg())
    m = s.stats.get("matte") or {}
    names = [p.name for p in s.plates]
    need("subject" not in names, str(names))
    need(m.get("used") is False, f"matte stats: {m}")
    need(len(s.plates) >= 4, str(names))
    rep = measure_shot(s, samples=12)
    need(rep["passed"], str(rep["failures"]))
    return f"{len(names)} plates, matte coverage {m.get('coverage', 0) * 100:.1f}%, passed"
