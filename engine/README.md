# engine — ANIME-MIND runtime

Working code for the pipeline described in `../project/`. PyTorch-free by
necessity: Windows Smart App Control blocks its unsigned DLLs on the build
machine, so every model runs on ONNX Runtime with the DirectML provider.

Read `../project/25_BUILD_LOG.md` for measured timings and the bugs that shaped
this code. Short version: four generated keyframes become a 19.5-second,
1280×720, 24 fps scene with dips and cuts, at $0. Per shot that is **5.8–7.7 s
to build** (upscale + depth + matte + segmentation + split) and **0.1–0.6 s per
frame to composite**, depending on how loaded the machine is.

## What works today

| Stage | Module | Status |
|---|---|---|
| Anime keyframes (SD1.5, int8 ONNX) | `anime_mind/sd15.py` | 43–62 s per key at 768×448 / 26 steps |
| CLIP tokenizer | `anime_mind/clip_bpe.py` | verified against canonical CLIP ids |
| Anime upscaler (Real-ESRGAN x4) | `anime_mind/upscale.py` | 2–6 s per key, tiled, seam-free |
| Monocular depth | `anime_mind/onnx_depth.py` | 0.3–0.7 s warm on DirectML |
| Character matte (ISNet-anime) | `anime_mind/matte.py` | 0.2 s per key on the unenhanced key; one rigid subject plate |
| Semantic regions (SegFormer-B0 ADE20K) | `anime_mind/semantic.py` | 0.6–2.5 s per key, 150 classes |
| Semantic plate split + row-fill backplate | `anime_mind/plates.py` | 0.9–1.6 s per key, 5–6 plates |
| Depth-band split (fallback) | `anime_mind/layers.py` | still available via `--plates depth` |
| 2.5D camera + parallax | `anime_mind/parallax.py` | 3 warps per plate (colour, alpha, depth) |
| Per-pixel fog, dust, bloom, grade | `anime_mind/atmosphere.py` | aerial perspective from the depth field |
| Shot (one key, one move) | `anime_mind/shot.py` | — |
| Scene (edit list, cuts/dips/dissolves) | `anime_mind/scene.py` | 0.1–0.6 s/frame at 720p |
| Shot QC (identity, flicker, exposed fill) | `anime_mind/qc.py` | `scene.py --qc`, gates retakes |
| Frame interpolation (RIFE) | `anime_mind/interp.py` | works, ~1 s/frame, currently unused |
| Regression gate | `tools/selftest.py` | 60 checks, no GPU needed |

## Setup

```bat
python -m venv E:\am\.venv
E:\am\.venv\Scripts\python.exe -m pip install -r engine\requirements.txt
```

FFmpeg must be on `PATH`. Models go in `E:\am\models` (see the download
commands in `project/25_BUILD_LOG.md` §12). Paths are configurable per call but
default to that layout.

## Run

**A whole scene.** This is the primary entry point. The edit list is plain JSON
because shot length and cutting are authoring decisions, not model outputs:

```bat
E:\am\.venv\Scripts\python.exe engine\scene.py ^
  --edit engine\examples\scene_example.json --out E:\am\work\scene\scene.mp4
```

Per-shot `transition` is the transition *before* that shot — `{"kind": "cut"}`,
`{"kind": "dip", "seconds": 1.2}` or `{"kind": "dissolve", "seconds": 0.7}`.
Use a dip, not a dissolve, between unrelated scenes: a dissolve shows both
images at once and reads as a rendering fault.

Add `--qc` to measure each built shot before encoding: zero-camera identity
against the key, structural flicker across the camera path (effects off), and
the fraction of the frame showing backplate pixels invented by row fill
(disocclusion). The report is stored under `per_shot[].qc` in the metrics JSON,
and the command exits non-zero if any shot crosses the thresholds in
`anime_mind/qc.py`.

**One shot, with its innards dumped** (depth map, plates, midpoint composite):

```bat
E:\am\.venv\Scripts\python.exe engine\demo_still.py ^
  --image E:\am\work\gen\key.png --out E:\am\work\shot --size 1280x720 ^
  --seconds 6 --camera dolly --layers 5 --upscale
```

**A keyframe.** Shell quoting is unreliable in this environment; for anything
with commas or quotes, drive the API from a small script:

```python
from anime_mind.sd15 import SD15, save_rgb
sd = SD15()
rgb, stats = sd.txt2img("empty train station at dawn, masterpiece, best quality",
                        steps=26, cfg=7.5, size=(768, 448), seed=2)
save_rgb(r"E:\am\work\gen\station.png", rgb)
```

`size` must be a multiple of 64 in both axes. 768×432 looks like the obvious
16:9 choice and fails deep in the UNet with `The parameter is incorrect`; the
guard in `txt2img` says so explicitly. Use 768×448 and let `cover()` crop.

**Regenerate the four scene keys deterministically:**

```bat
E:\am\.venv\Scripts\python.exe engine\tools\keys.py ^
  --sheet engine\examples\keys_example.json --out E:\am\work\gen
```

The sheet records prompts, seeds and sampling settings; existing files are
skipped unless `--force`. Character continuity uses one canonical description
and fixed base seed via the `{character}` template in
`anime_mind/identity.py`.

**Contact sheet**, for actually looking at the result:

```bat
E:\am\.venv\Scripts\python.exe engine\tools\sheet.py ^
  --video E:\am\work\scene\scene.mp4 --out sheet.png --n 12 --cols 4
```

## Test

```bat
E:\am\.venv\Scripts\python.exe engine\tools\selftest.py
```

60 checks over the tokenizer, the DDIM schedule, the plate split, semantic
regions/plates, shot QC, the identity prompt template, the scene timeline and
the compositor. No model files or GPU required, so it can gate every commit.
It has already caught real bugs: depth field double-counting the backplate
(which inverted the fog), broken seam continuity in the hole fill, and a
subject plate that was not un-premultiplied against the backplate.

## Conventions

- **Nearness**, not depth: 1.0 at the camera plane, 0.0 at infinity. Depth
  Anything already outputs inverse depth, so no sign flip is needed.
- Plates are drawn farthest-first. The **backplate is the key itself**, forced
  opaque at nearness 0, with the character rebuilt behind by row interpolation
  (`fill_behind`). It is not the farthest semantic region and not a depth band.
- Only the backplate is filled. Every other region plate keeps the key's own
  RGB in its holes and is only ever sampled through its feathered rim.
- A character matte is one rigid plate; that plate's RGB is un-premultiplied
  against the backplate so transparent hair does not blend the background twice.
  The matte runs on the **unenhanced** key (Real-ESRGAN sparkle and sharpening
  halos inflate ISNet's coverage on detailed backgrounds), and only the solid
  core (`matte >= 0.5`) is row-filled in the backplate; the soft fringe keeps
  the key as its base so rest-frame compositing is exact.
- Regions are ordered by measured depth where the depth model is informative;
  unmeasured far regions use a class prior scaled into the gap below the
  nearest measured region. Regions below nearness 0.02 are dropped.
- Each plate carries a **per-pixel depth field**, composited with the same
  `over` operator as colour. Fog is therefore applied once, to the depth of the
  visible surface — per-plate scalar fog leaves a visible hairline at every
  plate boundary.
- Camera translation is kept ≤4 % of frame width, and **every camera path starts
  at rest** (zero pan/zoom), so frame 0 reproduces the generated key exactly.
  Larger moves expose large disocclusions, and occluded pixels are genuinely
  unknown — they can only be guessed.
- Rendering is deterministic for a given seed, so frame-diff regressions work.

## Licence notes

Anything V5 is CreativeML OpenRAIL-M (use restrictions apply, non-commercial in
practice for most teams). Real-ESRGAN anime weights are BSD-3-Clause. RIFE is
MIT. Depth Anything V2 Small is Apache-2.0. ISNet-anime (`skytnt/anime-seg`) is
Apache-2.0. SegFormer-B0 ADE20K weights come from
`nvidia/segformer-b0-finetuned-ade-512-512`; its HF licence field is empty, so
check it before shipping. See `../project/20_LEGAL_ETHICS.md` and
`../project/24_BIBLIOGRAPHY.md` before shipping anything.
