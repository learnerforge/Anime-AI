# Data inventory — ANIME-MIND

Everything the working engine reads, generates and measures, with exact
locations, sizes, hashes and values. Measured on the build machine
(Windows, RTX 3050 Laptop 6 GB, `E:\am\.venv` Python 3.11.9, ONNX Runtime
1.24.4 DirectML, no PyTorch) on **2027-01-01**. Sizes are decimal MB unless
marked MiB; `sha` is the first 12–16 hex characters of SHA-256.

Two data stores exist:

| Store | Path | In git? | Holds |
|---|---|---|---|
| Repository | `E:\GitHub Projects\Anime-AI` | yes | engine code, 30 markdown files (25 numbered spec docs + 4 READMEs + this inventory), `bench/` scripts + manifest, `engine/examples/*.json`, this inventory |
| Working store | `E:\am` | no (large / generated) | `.venv`, `models/` (1.60 GB), `work/` (keys, scenes, videos, test reports) |

Nothing in the working store is needed to *read* the docs; everything except
the generated videos/keys can be recreated from the prompts and seeds below.
No training data has been downloaded or ingested.

---

## 1. Models — `E:\am\models` (1,597.79 MB on disk)

Three terms are used for the model counts in this document and the other docs:

- **6 model families** on disk: Anything V5 SD1.5, Depth Anything V2, ISNet-anime, SegFormer-B0, Real-ESRGAN and RIFE. Five families are used by the active pipeline; RIFE is unused.
- **7 pipeline-checked model files**: the files `engine/run_all.py` checks before a run — depth, SD1.5 text encoder, SD1.5 UNet, SD1.5 VAE decoder, ISNet, SegFormer and Real-ESRGAN. The three SD1.5 files belong to one family.
- **8 required ONNX graphs**: the `.onnx` main graphs the `real-assets` test requires — the 7 pipeline-checked files plus the RIFE graph.

| Role | Source (Hugging Face) | Files (relative to `E:\am\models`) | Size | sha256 | Licence | Code |
|---|---|---|---|---|---|---|
| Monocular depth | `onnx-community/depth-anything-v2-small` | `depth-anything-v2-small\onnx\model_fp16.onnx` | 49.64 MB | `2df6223f206b` | Apache-2.0 | `onnx_depth.py` |
| SD1.5 UNet | `latentdivergence/anything-v5-int8-onnx` | `anything-v5-int8-onnx\unet\model.onnx`<br>`anything-v5-int8-onnx\unet\model_int8.onnx.data` | 1.89 MB<br>860.85 MB | `1f6aa9f4f995`<br>`718a9d24822a` | CreativeML OpenRAIL-M | `sd15.py` |
| SD1.5 text encoder | same | `anything-v5-int8-onnx\text_encoder\model.onnx`<br>`anything-v5-int8-onnx\text_encoder\model_int8.onnx.data` | 0.42 MB<br>123.42 MB | `5e513044b9f6`<br>`834b5b73dacd` | OpenRAIL-M | `sd15.py` |
| SD1.5 VAE decoder | same | `anything-v5-int8-onnx\vae_decoder\model.onnx` | 198.08 MB | `1f075dc6c5c5` | OpenRAIL-M | `sd15.py` |
| SD1.5 VAE encoder | same | `anything-v5-int8-onnx\vae_encoder\model.onnx` | 136.76 MB | `cff2250c3c62` | OpenRAIL-M | on disk, **unused** |
| CLIP BPE tokenizer | same | `anything-v5-int8-onnx\tokenizer\vocab.json` (49408 tokens)<br>`anything-v5-int8-onnx\tokenizer\merges.txt` | 1.11 MB<br>0.57 MB | `fd67774a8697`<br>`0bc769594474` | OpenRAIL-M | `clip_bpe.py` |
| Subject matte | `skytnt/anime-seg` | `anime-seg\isnetis.onnx` | 176.07 MB | `f15622d853e8` | Apache-2.0 | `matte.py` |
| Semantic regions | `Xenova/segformer-b0-finetuned-ade-512-512` | `segformer-ade-b0\onnx\model_fp16.onnx` | 7.94 MB | `c6ee378a26bb` | HF licence field empty — confirm before shipping | `semantic.py` |
| Upscaler x4 | `RekluzLabs/realesrgan_anime6b.onnx` | `realesrgan_anime6b.onnx` | 18.35 MB | `45bd54934aea` | BSD-3-Clause | `upscale.py` |
| Frame interpolation | `t9749/rife-4.25-lite-onnx` | `rife_v425lite.onnx` | 22.68 MB | `702802d0862a` | MIT | `interp.py` (unused) |

Totals:

- **8 required ONNX graphs** (`.onnx` main graphs only): 475.07 MB — this is
  the figure the `real-assets` test asserts is `> 450 MB`.
- **All files on disk** (including the external int8 `.data` weight files, the
  tokenizer, config JSONs and the unused VAE encoder): **1,597.79 MB**.
- Unit note: earlier docs quote some sizes in MiB (e.g. depth 47.3 MiB =
  49.64 MB, ISNet 167.9 MiB = 176.07 MB). This table is decimal MB.
- Model constants that are data contracts: SD1.5 `VAE_SCALE = 0.18215`,
  DDIM 26 steps `999..0`, image size multiple of 64 (768×448), SegFormer
  input /32, ISNet BGR input with RGB mean `[0.406, 0.456, 0.485]` and std
  `[0.225, 0.224, 0.229]`, depth input multiple of 14.

---

## 2. Generated keyframes — `E:\am\work\gen`

Produced by `engine/tools/keys.py --sheet engine/examples/keys_example.json
--out E:\am\work\gen`: Anything V5 int8, 768×448, 26 steps, CFG 7.5,
DirectML. Each is a 768×448 PNG and the run records its manifest in
`keys.json` (fields: `prompt`, `negative`, `steps`, `cfg`, `size`, `seed`,
`encoder_s`, `unet_s`, `unet_per_step_s`, `vae_s`, `total_s`, `providers`,
`file`, `wall_s`).

| File | Seed | Prompt | PNG size | sha256 | Wall time (UNet/step) |
|---|---|---|---|---|---|
| `sc_road.png` | 11 | empty countryside road at dawn, anime background, power lines, telephone poles, trees, soft morning mist, no people, masterpiece, best quality | 0.51 MB | `f8c37dbd69001fce` | 49.1 s (1.615 s) |
| `sc_station.png` | 22 | empty train station at dawn, cherry blossom petals, platform, soft morning light, anime background, no people, masterpiece, best quality | 0.52 MB | `36ce44282bdff696` | 66.7 s (2.536 s) |
| `sc_classroom.png` | 33 | empty school classroom at dusk, desks and chairs, warm sunlight through windows, anime background, no people, masterpiece, best quality | 0.46 MB | `d9278bdfa4d83259` | 67.5 s (2.563 s) |
| `sc_rooftop.png` | 44 | anime girl standing on a school rooftop seen from behind, school uniform, wind in her hair, distant city, dusk sky, masterpiece, best quality | 0.53 MB | `dee2c6b99c6faf86` | 68.3 s (2.594 s) |

- Negative prompt for all four: `lowres, bad anatomy, worst quality, low
  quality, jpeg artifacts, blurry, watermark, text`.
- `sc_rooftop.png` came from the sheet entry `"{character}, wind in her hair,
  distant city, dusk sky, masterpiece, best quality"` with the character
  block `{name: mio, seed: 44, description: "anime girl standing on a school
  rooftop seen from behind, school uniform"}` (see `anime_mind/identity.py`).
- `keys.json` sha256: `545c5c97043625fa`; providers recorded:
  `['DmlExecutionProvider', 'CPUExecutionProvider']`.

### Random-prompt case — `E:\am\work\random`

| File | What | Details |
|---|---|---|
| `rand_39861.png` | generated key | 768×448, 0.54 MB, sha `8e2d36d3e92e337b`, seed 39861 |
| `keys.json` | manifest | prompt: "anime girl kneeling in a field of white flowers at dawn, morning mist, hair in the wind, serene expression, masterpiece, best quality"; 26 steps, CFG 7.5; encoder 0.45 s, UNet 69.71 s (2.681 s/step), VAE 2.28 s, total 72.5 s |
| `case.txt` | case record | id `rand_39861`, seed 39861, prompt |
| `scene.json` | 4.0 s edit list | 1280×720, 24 fps, 1 shot, camera `push`, amp 0.6, matte on, semantic plates, fog 0.02, dust 0.25, grain 0.014, layers 5 |
| `sheet.json`, `sheet.png` | contact sheet | 0.98 MB, sha `68f4f7fdeb1239ff` |
| `random.mp4` | output | see §4 |
| `random_metrics.json` | measured report | see §5 |

---

## 3. Scene edit data — `engine/examples/`

| File | Purpose | Key values |
|---|---|---|
| `engine/examples/keys_example.json` | key sheet for `tools/keys.py` | size `[768, 448]`, steps 26, cfg 7.5, negative prompt, character `mio` seed 44, 4 keys (seeds 11/22/33/44) |
| `engine/examples/scene_example.json` | edit list for `engine/scene.py` | size `[1280, 720]`, fps 24, default transition `cut`, dip colour `[0.055, 0.038, 0.042]`, layers 5, sharpen 0.35, fog 0.02, dust 0.25, grain 0.014, tile 256; 4 shots: `sc_road` 5.0 s `pan_right` amp 1.0; `sc_station` 4.5 s `drift` amp 0.8, dip 1.4 s in; `sc_classroom` 4.5 s `push` amp 0.5, cut in; `sc_rooftop` 5.5 s `tilt` amp 0.7, dip 1.0 s in |
| `bench/manifest.json` | 309 bench scripts | index, file, group, name, real flag; 276 synthetic + 33 real |
| `engine/examples/` + `engine/anime_mind/learned.py` | ML critic | 12 features, 7 composite degradation ops, ridge alpha 1.0, logistic lr 0.5 / L2 0.01 / 400 epochs; trained model at `E:\am\work\critic\critic_model.json` |

Edit-list fields the code reads: `size`, `fps`, `transition`, `dip_colour`,
`layers`, `sharpen`, `fog`, `dust`, `grain`, `tile`, `plates`, `matte`,
`upscale`, and per shot `image`, `seconds`, `camera`, `amp`, optional
`transition` (`cut`, `{kind: dissolve, seconds}`, `{kind: dip, seconds}`, or a
bare number = dissolve), optional per-shot overrides.

---

## 3b. Learned quality critic (ML model) — `E:\am\work\critic\critic_model.json`

Trained by `engine/tools/critic.py train` from the five real keys
(`sc_road.png`, `sc_station.png`, `sc_classroom.png`, `sc_rooftop.png`,
`rand_39861.png`; contact sheets skipped) with 24 samples per image = 120
samples (5 untouched + 115 composite degradations), seed 7, 25 % held out
(90 train / 30 test). Features and
algorithms are in `engine/anime_mind/learned.py`; model JSON contains
standardizer mean/scale, ridge coef/intercept, logistic coef/intercept and
metrics.

| Metric | Value |
|---|---|
| Ridge R2 (held-out) | 0.9506 |
| Ridge MAE (held-out) | 0.0432 |
| Logistic accuracy (held-out) | 1.000 |
| Logistic log-loss (held-out) | 0.0802 |
| Train R2 / accuracy | 0.9646 / 0.9778 |
| Top ridge features | lum_mean 0.233, sat_std 0.158, contrast 0.152, lum_std 0.106, colorfulness 0.100 |
| Real-key scores | all 5 pass; quality 1.000 station/classroom, 0.889 rooftop, 0.845 road, 0.785 random; min pass_prob 0.981 |

The critic JSON is a runtime artifact under `E:\am\work\critic\` (not in git).
It is supervised learning on synthetic degradation labels, not reinforcement
learning; it does not update ONNX generator weights.

---

## 4. Rendered videos

| Artifact | Path | Spec | Render time | Size | sha256 | QC |
|---|---|---|---|---|---|---|
| Four-key scene (baseline, 2026-12-26) | `E:\am\work\scene4\scene.mp4` | 19.5 s, 1280×720, 24 fps, 468 unique/written frames, 4 shots, starts `[0, 5.0, 9.5, 14.0]`, transitions dip 1.4 s / cut / dip 1.0 s, libx264 CRF 16 | 84.84 s = **0.181 s/frame**, 5.52 fps, 0.23× realtime | 43.49 MB | `a4c9a592e65ba487` | all 4 shots PASS |
| Four-key scene (`engine/run_all.py`, 2027-01-01) | `E:\am\work\scene\scene.mp4` | identical spec, bit-identical MP4 to the 2026-12-26 re-run | 109.26 s = **0.233 s/frame**, 4.28 fps, 0.18× realtime (133.3 s whole `run_all.py` incl. 24.0 s of shot builds) | 43.48 MB | `67c2b568f35545e0` | all 4 shots PASS |
| Random-prompt shot | `E:\am\work\random\random.mp4` | 4.0 s, 1280×720, 24 fps, 96 unique/written frames, 1 shot (`push`, amp 0.6) | 22.17 s = 0.231 s/frame, 4.33 fps, 0.18× realtime | 9.67 MB | `82e3c3d2b2051107` | PASS |
| Contact sheet (scene4) | `E:\am\work\scene4\sheet.png` | contact sheet of `scene4\scene.mp4` | — | 1.75 MB | `7acee001a5803ef6` | — |
| Contact sheet (random) | `E:\am\work\random\sheet.png` | contact sheet of `random.mp4` | — | 0.98 MB | `68f4f7fdeb1239ff` | — |

All three videos are **silent** (libx264 video only; no audio stream exists in
the pipeline). Metrics files: `scene4\scene_metrics.json`,
`scene\scene_metrics.json`, `random\random_metrics.json`.

`scene4\` also holds the diagnostic images from the matte/upscale study
(`matte*.png`, `m_*.png`, `rooftop_*.png`, `seg_*.png`) — analysis
artifacts, not pipeline outputs.

---

## 5. Per-shot measured data (QC gate)

QC thresholds (`engine/anime_mind/qc.py`): `identity_mean 0.005`,
`identity_hot_frac 0.005`, `flicker_mean 0.010`, `flicker_max 0.020`,
`exposed_fill_max 0.050`; 24 samples per shot. Identity = rest frame vs
delivery key; flicker = frame-to-frame diff along the camera path (atmosphere
off); exposed_fill = visible fraction of row-filled backplate pixels.

### Four-key scene (`scene4\scene_metrics.json`, baseline)

| Shot | Sec | Camera / amp | Transition in | Plates (order: name @ nearness) | Subject matte | Identity mean / hot | Flicker mean / max | Exposed fill max | QC |
|---|---|---|---|---|---|---|---|---|---|
| `sc_road.png` | 5.0 | `pan_right`, 1.0 | cut | 6: backplate 0.0, sky+1 0.0414, earth+13 0.2639, tree+4 0.4647, earth+7 0.7459, land 0.9339 | not used (0.0 %) | 0.0 / 0.0 | 0.00236 / 0.00343 | 0.0 | PASS |
| `sc_station.png` | 4.5 | `drift`, 0.8 | dip 1.4 s | 5: backplate 0.0, painting+2 0.1116, wall+9 0.2983, ceiling+5 0.4883, floor+3 0.699 | not used (0.0 %) | 0.0 / 0.0 | 0.00401 / 0.00644 | 0.0 | PASS |
| `sc_classroom.png` | 4.5 | `push`, 0.5 | cut | 6: backplate 0.0, windowpane+4 0.1462, floor+8 0.2695, floor+3 0.5495, floor+9 0.7062, chair+3 0.8441 | not used (0.0 %) | 0.0 / 0.0 | 0.00143 / 0.00210 | 0.0 | PASS |
| `sc_rooftop.png` | 5.5 | `tilt`, 0.7 | dip 1.0 s | 5: backplate 0.0, building 0.1831, building+1 0.3027, floor+1 0.5881, subject 0.8565 | used, 24.05 % | 0.000867 / 0.000132 | 0.00602 / 0.00870 | 0.0048 | PASS |

Rooftop per-shot build details: key 448×768 → supersampled 1792×3072 →
delivery 1280×720 (scale 1.62, Real-ESRGAN), depth infer 0.401 s at input
518×924 (23.4 % of depth pixels clamped to 0), SegFormer 0.206 s / 5 regions
(`sky+4` 0.0093, `building` 0.1831, `building+1` 0.3027, `floor+1` 0.5881,
`subject` 0.8565), split 0.415 s, margin 45 px, matte 24.05 % (infer 0.090 s).
Rooftop identity quantiles: p99 0.00762, max 0.36398; flicker p95 0.00863;
exposed fill mean 0.00254.

### Random-prompt shot (`random\random_metrics.json`)

| Shot | Sec | Camera / amp | Plates | Subject matte | Identity mean / hot | Flicker mean / max | Exposed fill max | QC |
|---|---|---|---|---|---|---|---|---|
| `rand_39861.png` | 4.0 | `push`, 0.6 | 5: backplate 0.0, earth+2 0.151, plant+1 0.476, subject+1 0.7032, flower+1 0.9495 | used, 24.92 % | 0.000554 / 0.0 | 0.00235 / 0.00346 | 0.00048 | PASS |

### Notes on the scene runs

- The 2027-01-01 `run_all.py` run (`scene\scene_metrics.json`) produced the
  same 4 QC passes: rooftop identity 0.000866 / hot 0.000133, flicker
  0.00602 / 0.00869, exposed fill 0.0048; all environment shots 0.0 identity.
  The four shots built in 2.3–2.9 s each; whole-command wall time 133.3 s.
- Small differences between runs: `split_s` (0.3–1.0 s), and merged semantic
  region names/order can differ slightly (e.g. `earth+13` vs `earth+16`,
  `wall+9` vs `wall+8`) because tied nearness values make region merge order
  non-unique. Plate counts and nearness values stay within ~0.02.
- Timings depend on machine load: `scene4` baseline render 84.84 s
  (0.181 s/frame); 2026-12-26 re-run 125.47 s (0.268 s/frame); 2027-01-01
  `run_all.py` run 109.26 s (0.233 s/frame). All three encode the same
  19.5 s, 468-frame scene.

---

## 6. Result/metrics JSON schemas (as produced by the code)

### `scene_metrics.json` (written beside the MP4)

Top level: `out`, `size [w, h]`, `out_fps`, `frames_written`,
`frames_unique`, `render_s`, `s_per_frame`, `fps_render`, `crf`, `encoder`,
`shots` (count), `duration_s`, `starts` (per-shot start seconds),
`transitions` (`{kind, seconds}` between shots), `dip_colour`, `scene_render_s`,
`realtime_x`, `per_shot[]`.

Per shot: `image`, `seconds`, `camera`, `amp`, `matte {coverage, used,
infer_s}`, `plates_mode`, `transition_in`, `key {from_hw, supersampled_hw,
to_hw, s, model}`, `depth {infer_s, net_input_hw, own_session}`, `seg
{infer_s, regions[{name, nearness, coverage, confidence}]}`, `split_s`,
`plates [{name, order, nearness, coverage}]`, `margin_px`, and with `--qc`:
`qc {samples, identity {mean, p99, max, hot_frac}, flicker {mean, p95, max},
exposed_fill {mean, max}, thresholds, failures[], passed}`.

### Test report JSON (`testcases.py --json PATH`)

`cases`, `passed`, `skipped`, `failed`, `seconds`, `synthetic_total` (276),
`real_total` (33), `groups {group: {pass, skip, fail}}`, `results[]` (per
case: group, name, real, status, detail, error, seconds).

### Bench round JSON (`bench/runs/round_NNNN/`)

`results/<script>.json` per script: `group`, `name`, `real`, `status`
(`pass|skip|fail`), `detail` (measured value), `error`, `seconds`, `index`,
`file`, `returncode`, `wall_seconds`, `timed_out`, `at`, `stdout`, `stderr`.
`summary.json`: `round`, `started`, `finished`, `scripts`, `passed`,
`skipped`, `failed`, `seconds`, `jobs`, `synthetic_only`, `groups`,
`failures[]`, `timed_out[]`, `dir`. `round.json`: `{summary, results[]}`.
`history.jsonl`: one summary line per completed round.

---

## 7. Test data and reports

| Where | What | Measured |
|---|---|---|
| `bench\runs\round_0001`, `0003`–`0012` | 11 complete historical rounds of the 176 standalone scripts (pre-ML) | **176 passed / 0 skipped / 0 failed** per round (1,936 script runs) |
| `bench\runs\round_0013` | complete round of the 269 standalone scripts (first ML matrix) | **269 passed / 0 skipped / 0 failed** in 386.5 s |
| `bench\runs\round_0014` | complete round of the 289 standalone scripts (+20 ML cases) | **289 passed / 0 skipped / 0 failed** in 415.0 s |
| `bench\runs\round_0015` | complete round of the 309 standalone scripts (+20 more ML cases) | **309 passed / 0 skipped / 0 failed** in 402.4 s |
| `bench\scripts\` (309 files) + `bench\manifest.json` | regenerated after 40 extra ML cases (two waves of 20) | 276 synthetic + 33 real |
| `bench\history.jsonl`, `latest_summary.json`, `state.json` | round history, newest summary, next round number (16) | round times: 0001 194.3 s; 0003 327.2 s; 0004 309.9 s; 0005 321.7 s; 0006 319.5 s; 0007 288.3 s; 0008 306.5 s; 0009 319.2 s; 0010 294.2 s; 0011 183.3 s; 0012 173.1 s; 0013 386.5 s; 0014 415.0 s; 0015 402.4 s |
| `E:\am\work\tests\report.json` | pre-ML full in-process matrix with `--real` | 176 passed, 0 skipped, 0 failed |
| `E:\am\work\tests\report_ml.json` | full in-process matrix with `--real` after the first ML critic wave | 269 passed, 0 skipped, 0 failed |
| `E:\am\work\tests\report_ml2.json` | full in-process matrix with `--real` after 20 extra ML cases | 289 passed, 0 skipped, 0 failed |
| `E:\am\work\tests\report_ml3.json` | full in-process matrix with `--real` after 40 extra ML cases | 309 passed, 0 skipped, 0 failed |
| `E:\am\work\tests\critic_train.txt` | `critic.py train` output | ridge R2 0.9506, MAE 0.0432, logistic acc 1.000, log-loss 0.0802 |
| `E:\am\work\critic\critic_model.json` | trained quality critic JSON runtime artifact | 12 features, 5 images, 120 samples (90 train / 30 test) |
| `E:\am\work\tests\synth_report.json` | synthetic only | 149 passed |
| `E:\am\work\tests\real_report.json`, `real_models_report.json` | real subsets | 27 passed / 10 passed |
| `E:\am\work\tests\run_*.txt`, `final_stdout.txt`, `*_stderr.txt` | captured stdout/stderr of runs | — |
| `E:\am\work\tests\run_all_console.txt` | output of `engine/run_all.py` (2027-01-01) | 4 keys skipped, 4/4 shots QC PASS, 468 frames, 109.26 s render, 133.3 s total, exit 0 |
| `E:\am\work\tests\run_all_ml3_console.txt` | output of `engine/run_all.py` after the 309-case wave (2027-01-01) | 4 keys skipped, 4/4 shots QC PASS, 468 frames, 250.59 s render, 313.4 s total, exit 0; output bit-identical (sha256 67c2b568…) |
| `E:\am\work\tests\random_render_console.txt` | output of `engine/scene.py` on `random/scene.json` (2027-01-01) | 5 plates, QC PASS, 96 frames, 49.06 s render, sha256 8057004d… |

Group counts: synthetic `image_ops` 9, `camera` 11, `parallax` 20,
`atmosphere` 20, `layers` 10, `tokenizer` 1, `ddim` 3, `semantic` 17,
`plates` 14, `identity` 5, `qc` 8, `scene` 14, `render` 10, `cli` 7,
`ml` 127 (276); real `real-assets` 7, `real-models` 10, `real-pipeline` 10,
`ml` 6 (33).

---

## 8. Reproducing the data

```bat
:: complete project: keys (skipped if present) -> build shots -> QC -> MP4
E:\am\.venv\Scripts\python.exe engine\run_all.py

:: same with the full test gate first (selftest 60 checks + 309 cases --real)
E:\am\.venv\Scripts\python.exe engine\run_all.py --tests

:: regenerate the four keys deterministically (43-68 s each)
E:\am\.venv\Scripts\python.exe engine\run_all.py --force-keys

:: standalone steps
E:\am\.venv\Scripts\python.exe engine\tools\keys.py --sheet engine\examples\keys_example.json --out E:\am\work\gen
E:\am\.venv\Scripts\python.exe engine\scene.py --edit engine\examples\scene_example.json --out E:\am\work\scene\scene.mp4 --qc

:: tests
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --real --json E:\am\work\tests\report.json
E:\am\.venv\Scripts\python.exe engine\tools\selftest.py
```

No dataset, annotation store or trained checkpoint is included because none
exists yet (see `project/06_INGEST_PIPELINE.md`,
`project/07_ANNOTATION_SCHEMA.md`, `project/15_TRAINING.md`).
