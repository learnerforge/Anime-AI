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
| Learned quality critic (ML) | `anime_mind/learned.py`, `tools/critic.py` | 12 image features, NumPy ridge + logistic regression, JSON model |
| Development test matrix | `tools/testcases.py` + `cases_core.py`, `cases_stack.py`, `cases_real.py`, `cases_ml.py` | **309 named cases, all passing** (276 synthetic, 33 real-model) |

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

Two layers: a fast regression script and the full named-case matrix. Both
exit non-zero on failure.

```bat
:: 1. named development matrix — 276 synthetic cases, no model files, no GPU (~38 s)
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py

:: 2. full matrix — adds 33 real-model cases on E:\am\models + generated keys (~2-3 min total)
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --real ^
  --json E:\am\work\tests\report.json

:: options: one group, only real cases, list all names, tracebacks, keep scratch files
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --group semantic --verbose
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --real-only
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --list
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --keep

:: 3. the original 60-check regression gate (also run as a case in the `cli` group)
E:\am\.venv\Scripts\python.exe engine\tools\selftest.py
```

**Measured 2027-01-01 (after 40 extra ML cases):** synthetic **276 passed /
0 failed in ~38 s**; with `--real` **309 passed / 0 skipped / 0 failed**
(report at `E:\am\work\tests\report_ml3.json`). `selftest.py`: 60 checks, all
pass.

### Matrix layout

| File | Registers | Count |
|---|---|---|
| `tools/testcases.py` | Runner, registry, CLI (`--real`, `--real-only`, `--group`, `--list`, `--json`, `--verbose`, `--keep`), `Skip` handling, per-case scratch dir | — |
| `tools/cases_core.py` | `image_ops` 9, `camera` 11, `parallax` 20, `atmosphere` 20, `layers` 10, `tokenizer` 1, `ddim` 3 | 74 synthetic |
| `tools/cases_stack.py` | `semantic` 17, `plates` 14, `identity` 5, `qc` 8, `scene` 14, `render` 10, `cli` 7 | 75 synthetic |
| `tools/cases_ml.py` | `ml` 127 synthetic, `ml` 6 real | 133 (127 synthetic + 6 real) |
| `tools/cases_real.py` | `real-assets` 7, `real-models` 10, `real-pipeline` 10 | 27 real |

Synthetic cases build tiny arrays in memory, write MP4s/PNGs to a temporary
directory (removed unless `--keep`), and test the real CLI entry points
(`selftest.py`, `scene.py --help`, `keys.py`, `sheet.py`, `demo_still.py`).
They need FFmpeg for the encoder cases but never a model file.

Real cases load the ONNX sessions on DirectML (sessions are cached across
cases), read the four keys in `E:\am\work\gen`, and build real shots. Any
missing model or key raises `Skip`, so a clean clone reports them as skipped
rather than failed. They verify:

- **`real-assets`** — the 8 required ONNX graphs are present (the 7
  pipeline-checked model files plus RIFE; ~475 MB required, ~1.6 GB on disk
  with the extra VAE encoder), DirectML is
  available, the four keys and `keys.json` match, `keys_example.json` resolves
  to the recorded prompts/seeds, `scene_example.json` still describes the
  19.5 s / 4-shot scene, the random case (seed 39861) is intact, and the CLIP
  tokenizer gives canonical ids (`[49406, 320, 1125, 539, 320, 2368, 49407]`
  for "a photo of a cat"), pads to 77, round-trips words, and is prompt-sensitive.
- **`real-models`** — DDIM(26) is 999..0; SD1.5 text encoder is deterministic
  and prompt-sensitive (shape `(1, 77, 768)`); sizes not divisible by 64 are
  rejected; 1-step 64×64 sampling is deterministic for a seed and differs
  across seeds; CFG and non-CFG branches both run; Depth Anything returns a
  bounded, deterministic inverse-depth map with input /14; Real-ESRGAN tiled
  upscale matches whole-image output (tile diff 0.0035, brightness shift
  8.6e-05 on the synthetic key); RIFE maps identical frames to themselves
  (err 0.0002) and interpolates between different frames.
- **`real-pipeline`** — `prepare_key` returns plain==`matte_key` with
  upscaling off and keeps `matte_key` plain while the delivery key is enhanced;
  ISNet on the plain rooftop key covers 24.05 % (in the 15–35 % window) and
  leaks to 72.78 % on the sharpened ESRGAN key (the documented failure mode);
  SegFormer labels 13 ADE20K classes with agreement 1.0000; `Shot.build` on
  the rooftop yields 5 plates `[backplate, building, building+1, floor+1,
  subject]` with subject 24.1 % and **passes QC** (identity 0.00087, hot
  0.00013, flicker 0.0060/0.0087, exposed fill 0.0048); `--no-matte`,
  depth-band fallback, and an environment key with matte enabled each build
  and pass QC.

### Bugs the matrix caught while it was being written

| Bug | Effect | Fix |
|---|---|---|
| `semantic.prior_for` stripped only a trailing `+`, so `"sky+4"` missed the table | every `+N` region fell back to `DEFAULT_PRIOR` 0.45 | split on `+` and strip whitespace (`semantic.py`) |
| `semantic.regions` could emit duplicate region names when a merged group collided with a single component | ambiguous plate/report names | dedupe with the next free `+k` suffix (`semantic.py`) |
| `RealESRGAN.upscale` copied each tile up to its full border instead of only the interior partition | interior seams and a ~2.5 % brightness shift under tiling (mean diff 0.033 vs whole image) | centre each tile with `overlap` context and copy only its non-overlapping partition (`upscale.py`); diff drops to 0.0035, shift 8.6e-05 |
| CLIP BPE tokenises punctuation as its own `</w>` token | `decode(encode("sunset, soft rain!"))` canonicalises to `"sunset , soft rain !"` — expected CLIP behaviour, not a bug | documented and asserted in the tokenizer case |

A few earlier engine bugs were already caught by `selftest.py` and are
recorded in `../project/25_BUILD_LOG.md`: depth field double-counting the
backplate (inverted fog), broken seam continuity in the hole fill, and a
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

## Learned visual-quality critic (ML, pure NumPy)

`anime_mind/learned.py` is a small supervised-ML component that runs on the
same PyTorch-free stack. It extracts 12 deterministic features from an image
(`FEATURE_NAMES`: luminance mean/std, p95-p5 contrast, saturation mean/std,
Sobel edge density, colourfulness, warmth, luminance entropy, dark/bright
fractions, Laplacian sharpness), then trains:

- **Ridge regression** (closed-form L2, `RidgeRegressor`) to predict a 0..1
  quality score;
- **L2 logistic regression** (batch gradient descent, `LogisticRegression`) to
  predict pass probability.

Training data is generated deterministically from supplied keys: each sample
is a composite degradation (blur, noise, downscale, contrast, saturation,
JPEG, fade) at a known severity, so the label is `quality = 1 - severity`
(and `physics`-style pass label at 0.5). Models are saved as plain JSON; no
weights are updated during rendering. This is supervised learning, not
reinforcement learning and not fine-tuning of the ONNX generators.

```bat
:: train from the five real keys (default E:\am\work\gen + random)
E:\am\.venv\Scripts\python.exe engine\tools\critic.py train
:: metrics + feature importance
E:\am\.venv\Scripts\python.exe engine\tools\critic.py report
:: score keys (optionally --features)
E:\am\.venv\Scripts\python.exe engine\tools\critic.py score --image E:\am\work\gen\sc_rooftop.png
```

The default model path is `E:\am\work\critic\critic_model.json`. Measured on
the five real keys (120 samples, 30 held out, seed 7): ridge R2 **0.951**,
MAE **0.043**, logistic accuracy **1.000**. The test group `ml` adds **127
synthetic** cases (features, standardizer, both learners, every degradation,
dataset, model persistence, validation, determinism and CLI) and **6 real**
cases (saved model schema, scores on all five keys, degraded-key preference,
feature importance, fresh training on real keys, CLI scoring).

## Licence notes

Anything V5 is CreativeML OpenRAIL-M (use restrictions apply, non-commercial in
practice for most teams). Real-ESRGAN anime weights are BSD-3-Clause. RIFE is
MIT. Depth Anything V2 Small is Apache-2.0. ISNet-anime (`skytnt/anime-seg`) is
Apache-2.0. SegFormer-B0 ADE20K weights come from
`nvidia/segformer-b0-finetuned-ade-512-512`; its HF licence field is empty, so
check it before shipping. See `../project/20_LEGAL_ETHICS.md` and
`../project/24_BIBLIOGRAPHY.md` before shipping anything.

## Run the complete project (`run_all.py`)

`engine/run_all.py` is the single entry point for the whole working pipeline:
it checks the model files, skips key generation when the four keys exist (or
regenerates them with `--force-keys`), then calls `scene.py --qc` to build
every shot, run the QC gate and encode `E:\am\work\scene\scene.mp4` with
`scene_metrics.json` beside it. `--tests` runs `selftest.py` and
`testcases.py --real` first; `--no-encode`, `--no-upscale`, `--no-matte`,
`--plates depth`, `--work`, `--edit`, `--out`, `--crf` and `--qc-samples`
forward the same options as `scene.py`. Exit code is non-zero on a QC
failure. Every model, key, prompt, seed, hash and measured value is listed in
[`../DATA.md`](../DATA.md).

## Standing test bench (`bench/`)

For repeated execution outside a single process, [`../bench/`](../bench/README.md)
contains one standalone script per test case (`bench/scripts/`, 309 files) and
a round runner:

```bat
E:\am\.venv\Scripts\python.exe bench\run_round.py               :: 1 full round: 309 scripts
E:\am\.venv\Scripts\python.exe bench\run_round.py --rounds 3    :: 3 rounds back to back
E:\am\.venv\Scripts\python.exe bench\run_round.py --synthetic-only
E:\am\.venv\Scripts\python.exe bench\make_scripts.py            :: regenerate after matrix changes
```

Each script imports `bench/harness.py`, resolves exactly one case from the
`testcases.py` registry, runs it in a fresh scratch directory and writes a
result JSON; `run_round.py` pools the synthetic scripts (4 workers), runs the
33 real-model scripts one at a time so DirectML never holds two model sets,
writes per-round results to `bench/runs/round_NNNN/`, appends to
`bench/history.jsonl`, and updates `bench/latest_summary.json`. A lock file
prevents overlapping rounds; on startup the runner cleans `bench/tmp/` and
quarantines any incomplete round (no `summary.json`) to
`bench/runs/_incomplete/` so a killed round is never mistaken for a failing
one. Results and logs are git-ignored; code, scripts and `manifest.json` are
tracked.
