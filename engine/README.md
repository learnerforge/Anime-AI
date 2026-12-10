# engine — ANIME-MIND runtime

Working code for the pipeline described in `../project/`. PyTorch-free by
necessity: Windows Smart App Control blocks its unsigned DLLs on the build
machine, so every model runs on ONNX Runtime with the DirectML provider.

Read `../project/25_BUILD_LOG.md` for measured timings and the bugs that shaped
this code. Short version: one generated keyframe becomes a moving 8-second shot
in ~75 s on a 6 GB laptop GPU, at $0.

## What works today

| Stage | Module | Status |
|---|---|---|
| Anime keyframes (SD1.5, int8 ONNX) | `anime_mind/sd15.py` | works, 14 s @ 512²/12 steps, 35 s @ 30 steps |
| CLIP tokenizer | `anime_mind/clip_bpe.py` | verified against canonical CLIP ids |
| Monocular depth | `anime_mind/onnx_depth.py` | works on DirectML, 0.53 s warm |
| Depth-plate split | `anime_mind/layers.py` | works; band split, not semantic |
| 2.5D camera + parallax | `anime_mind/parallax.py` | works |
| Fog, dust, bloom, grade | `anime_mind/atmosphere.py` | works |
| Composite + encode | `anime_mind/render.py` | 0.037 s/frame at 768×512 |
| Upscaling | — | **not built** |
| Frame interpolation | — | **not built** (frames are duplicated: "on twos") |

## Setup

```bat
python -m venv E:\am\.venv
E:\am\.venv\Scripts\python.exe -m pip install -r engine\requirements.txt
```

FFmpeg must be on `PATH`. Models go in `E:\am\models` (see the download
commands in `project/25_BUILD_LOG.md` §12). Paths are configurable per call but
default to that layout.

## Run

Generate a key:

```bat
E:\am\.venv\Scripts\python.exe engine\anime_mind\sd15.py ^
  --prompt "<prompt>" --steps 30 --size 512 --seed 1 --out E:\am\work\gen\key.png
```

Shell quoting is unreliable in this environment; for anything with commas or
quotes, drive the API from a small script instead:

```python
from anime_mind.sd15 import SD15, save_rgb
sd = SD15()
rgb, stats = sd.txt2img("empty train station at dawn, masterpiece, best quality",
                        steps=24, cfg=7.5, size=(768, 512), seed=2)
save_rgb(r"E:\am\work\gen\station.png", rgb)
```

Turn a still into a shot:

```bat
E:\am\.venv\Scripts\python.exe engine\demo_still.py ^
  --image E:\am\work\gen\station.png --out E:\am\work\shot --size 768x512 ^
  --seconds 8 --camera dolly --layers 5
```

Outputs `shot.mp4`, `depth.png`, `depth_sbs.png`, `composite_mid.png`,
`plates/*.png` and `metrics.json` (every timing, measured).

## Conventions

- **Nearness**, not depth: 1.0 at the camera plane, 0.0 at infinity. Depth
  Anything already outputs inverse depth, so no sign flip is needed.
- Plates are drawn farthest-first; plate 0 is forced opaque and acts as the
  backplate, so the compositor never invents pixels per frame.
- Camera translation is kept ≤1.5 % of frame width. Larger moves expose large
  disocclusions, and occluded pixels are genuinely unknown — they can only be
  guessed.
- Rendering is deterministic for a given seed, so frame-diff regressions work.

## Licence notes

Anything V5 is CreativeML OpenRAIL-M (use restrictions apply, non-commercial in
practice for most teams). Depth Anything V2 Small is Apache-2.0. See
`../project/20_LEGAL_ETHICS.md` and `../project/24_BIBLIOGRAPHY.md` before
shipping anything.
