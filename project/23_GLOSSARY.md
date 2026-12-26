# 23 — Glossary

Terms used throughout the project, in the sense this project uses them. Where a term has a general meaning and a project-specific meaning, the project meaning is stated.

Alphabetical. Cross-references in brackets.

---

## Production terms first (the ones people misuse)

**Genga (原画)**
The key animation drawing — the pose that defines the action. In this project, "keyframe" means the generated equivalent of a genga. `06_INGEST_PIPELINE.md` §6.4

**Douga (動画)**
The in-between drawings that fill between genga. The thing this project *does not* generate per-frame; it is replaced by warping + interpolation.

**Sakuga (作画)**
An animation highlight — a passage where the drawing quality and motion deliberately exceed the surrounding scene. Usually hand-keyed by a specialist. The project cannot reproduce sakuga and does not try; it aims for consistent, well-timed acting instead.

**E-conte (絵コンテ) / storyboard**
The drawn shot plan: framing, camera, dialogue, duration. The human-authored ancestor of the beat sheet and shot list in `13_DIRECTOR.md`.

**Layout (レイアウト)**
The drawing that fixes camera, character positions and background perspective for a shot — effectively a hand-drawn version of the layer plan in `10_WORLD_3D.md`.

**On twos / on threes**
See the main entry under O.

---

## A

**Adapter (LoRA / DoRA / IP-Adapter)**
A small set of trained weights that modifies a frozen base model. *LoRA* modifies style/identity inside the model; *IP-Adapter* injects a reference image as a condition. `11_CHARACTER_SYSTEM.md`

**Aerial perspective**
The tendency of distant objects to become lower contrast and shift toward the fog colour. In this project it is *computed* from depth (`T(d) = exp(−βd)`), not prompted. `10_WORLD_3D.md` §10.5

**Alpha (α)**
Per-pixel opacity. In a layer stack, α defines the cutout; in performance curves, it can mean layer opacity during a blend.

**Analysis-by-synthesis**
Learning a decomposition model by requiring that re-rendering its output reproduces the input. The formal basis of the "reverse generation" loop. `04_ARCHITECTURE.md` §4.3

**AnimeShooter**
A 6.6 M-row shot-level anime dataset derived from YouTube. Research tier only: underlying rights unclear. `05_DATA_STRATEGY.md`

**AniSora (V3 / V3.1 / V3.2)**
An open anime video-generation family (Apache-2.0 for V3/V3.1; V3.2 built on Wan2.2). Does not fit 6 GB; cloud or benchmark use. `12_GENERATION.md`

**Annotation tiering (A/B/C)**
The licence classification of every asset: A clean/shippable, B research-only, C reference-only. Tier B may never influence a shipped output. `05_DATA_STRATEGY.md` §5.2

**APNG / RGBA plate**
A layer stored with transparency. "Plate" emphasises that it is a flat, pre-rendered image rather than a 3D object.

---

## B

**Beat**
The atomic unit of emotion and the director's planning unit: a moment with an emotion, an intensity, a function, and a duration. `13_DIRECTOR.md` §13.2

**Beat sheet**
The ordered list of beats for a scene, from which shots are generated.

**Blend (emotion blend)**
Up to three secondary emotions with weights attached to a primary. Real feelings are mixed; "bittersweet" is `joy 0.6 + sadness 0.4`.

**Boil**
Frame-to-frame instability in generated animation — lines shimmer, texture crawls, faces "melt". The single most damaging artefact in AI anime. Measured by the boil test. `16_EVALUATION.md` §16.2

**Bradley–Terry model**
A pairwise preference model: `P(a ≻ b) = σ(s(a) − s(b))`. Used for the preference head. `15_TRAINING.md` T4

---

## C

**CFG (classifier-free guidance)**
How strongly the generation follows the prompt versus the model's prior. Anime keys use 5–7; higher values cause over-saturation and artefacts.

**Cel shading**
Flat colour regions with hard shadow boundaries, characteristic of 2D animation. The reason photo-trained depth models struggle (`09_DEPTH_MODEL.md` §9.1).

**Character card**
The canonical JSON description of a character: palette, features, trigger token, voice, licence. `11_CHARACTER_SYSTEM.md` §11.2

**Character LoRA**
An adapter trained to reproduce one character consistently. Requires clean reference art and a fixed trigger token. `11_CHARACTER_SYSTEM.md` §11.4

**Cue (emotion cue)**
An *observable* behaviour — a brow movement, a gaze direction, a swallow, a music dropout. Cues are the atoms of annotation because they are reliable where "emotion words" are not. `08_EMOTION_MODEL.md` §8.4

**Cue vocabulary**
The closed, versioned list of allowed cues. Closed because free-text cues cannot be trained on consistently.

**Continuity state**
The per-scene ground truth (wardrobe, props, time of day, knowledge) that every shot must match. `07_ANNOTATION_SCHEMA.md` §7.12

---

## D

**DB (data budget)**
In context: the storage and capture plan. See `02_FEASIBILITY.md` §2.4.

**DepthAnything V2 / Video Depth Anything (VDA)**
Strong open monocular and video depth models (Apache-2.0 for the small variants). Used as teachers and fallbacks, not as the project's depth model. `09_DEPTH_MODEL.md`

**Depth band / ordinal band**
A coarse quantisation of depth into layers. The compositor only needs ordering, so ordinal supervision is cheap and sufficient. `09_DEPTH_MODEL.md` §9.3

**DINOv2**
A self-supervised vision backbone whose features are excellent for identity and structure. Frozen in this project to fit 6 GB. `09_DEPTH_MODEL.md` §9.4

**Disocclusion**
The area revealed behind a layer when the camera or the layer moves. Capped at 8–10% of frame area; larger reveals expose missing texture. `10_WORLD_3D.md` §10.4

**DPT decoder**
The dense-prediction transformer head used to turn backbone tokens into a full-resolution map.

**Dropout (music dropout)**
Deliberately removing the score at the emotional peak instead of swelling it. The project's signature audio move. `14_AUDIO.md` §14.5

---

## E

**ECU / CU / MS / FS / WS**
Shot scales: extreme close-up, close-up, medium shot, full shot, wide shot. Plus `MCU` (medium close) and `EWS` (extreme wide). `07_ANNOTATION_SCHEMA.md` §7.4

**Emotion event**
A time-bounded, per-character record of emotion + blend + intensity + suppression + transition + cues. The core annotation object. `07_ANNOTATION_SCHEMA.md` §7.9

**Emotion critic**
The trained model that reads a rendered clip and predicts its emotion and cues. Turns "does it feel right?" into a number. `08_EMOTION_MODEL.md` M1

**Expression bank**
A pre-generated set of 10–14 aligned expression bases per character, blended at runtime instead of re-diffusing faces. The key trick for facial stability. `11_CHARACTER_SYSTEM.md` §11.6

---

## F

**Foley**
Everyday sound effects (footsteps, cloth, doors) recorded or generated to match visible action. Its absence is the most common "this is AI" tell. `14_AUDIO.md` §14.6

**Full-render (path)**
The expensive route: a video diffusion model generates every frame. Explicitly *not* the primary architecture here.

---

## G

**Gate (identity gate)**
The automatic check every generated keyframe passes (cosine similarity, eye ratio, palette ΔE) before it can be used. No gate, no shot. `11_CHARACTER_SYSTEM.md` §11.5

**Golden set**
A frozen set of 20 prompts and 6 shot specs used for regression testing. Never changes. `16_EVALUATION.md` §16.9

**Grad checkpointing**
Trading compute for memory by recomputing activations during backward. Essential at 6 GB.

---

## H

**Hold**
A deliberate period of stillness in a performance, 0.5–3 s. Anime stillness is authored, not an absence of animation. `08_EMOTION_MODEL.md` §8.3

**Hunyuan3D 2.5**
A 3D generation model; shape-only fits ~6 GB. Used to build low-poly character proxies. `11_CHARACTER_SYSTEM.md` §11.8

---

## I

**Identity grid**
The human test: 20 varied shots of one character, shuffled; raters must say "same person". `16_EVALUATION.md` §16.3

**Intensity**
How strongly an emotion is *felt*, 0–1. Distinct from `visibility`. `08_EMOTION_MODEL.md` §8.2

**IP-Adapter**
An adapter that conditions generation on a reference image, used at 0.5–0.75 strength for identity.

---

## J

**J-cut / L-cut**
Audio-first / video-first edits: the next scene's sound starts before its picture (J), or the previous sound lingers over the new picture (L). Cheap professionalism. `13_DIRECTOR.md` §13.3

---

## K

**Key (keyframe / key drawing)**
In animation production, a drawing that carries the pose; in-between drawings fill between keys. Here: the 8–12 generated images per shot that are warped and interpolated into motion. `06_INGEST_PIPELINE.md` §6.4

**Key-drawing detection**
The ingest step that keeps only genuinely new drawings (pHash + frame-diff), reducing 24 fps to 8–14 unique drawings per second.

---

## L

**Latent**
The compressed representation a diffusion model actually denoises. "Latent caching" refers to storing these to speed up training.

**Layer / plate stack**
The core representation: ordered RGBA images at known relative depths. All parallax, fog, occlusion and compositing flows from this. `10_WORLD_3D.md`

**Leakage (emotional leakage)**
The small, involuntary signals of a suppressed emotion: an overly long blink, a swallow, a whitened knuckle. Modelled explicitly as `κ·intensity·suppression²`. `08_EMOTION_MODEL.md` §8.2

**Limited animation**
The deliberate use of holds, on-twos/on-threes timing and minimal movement — a stylistic language, not a cost compromise. Central to the project's feasibility.

**LTX-2**
A 19B open video model (community licence); runs at 4-bit on ~11 GB. Experiments only on 6 GB. `12_GENERATION.md`

---

## M

**`ma` (間)**
The Japanese concept of meaningful pause/negative space. In the director: a scheduled hold with no cut, no score, no camera move. `08_EMOTION_MODEL.md` §8.3

**Marigold**
A diffusion-based depth estimator; See-through ships an anime-finetuned variant used as a teacher.

**Mask (α mask / occlusion mask)**
A per-layer opacity map used to composite and occlude.

**Mugging**
Over-acting: every emotion at maximum amplitude with constant motion. The defining failure of emotion-conditioned generators, detected by the restraint test. `08_EMOTION_MODEL.md` §8.8

---

## N

**Narrative caption**
A free-text description of a shot's story content, used for retrieval and planning; not ground truth.

**NeRF / Gaussian splatting**
3D scene representations. Deliberately **not** used here: they fight flat shading and produce fuzzy lines. `10_WORLD_3D.md` §10.10

**NoobAI-XL**
A strong anime checkpoint whose licence forbids commercial use. Research only; must never enter a shipped render chain. `20_LEGAL_ETHICS.md` §20.4

---

## O

**On twos / on threes**
Drawing on every second or third frame (12 fps or 8 fps at 24 fps delivery). The default anime timing and the reason 12 fps keys + interpolation is authentic.

**Onset / hold / release**
The three durations that describe the *shape* of an emotional transition. `07_ANNOTATION_SCHEMA.md` §7.9

**OpenRAIL-M**
A licence family (SDXL, Illustrious) permitting commercial use with use-based restrictions. Per-checkpoint verification required.

**Ordinal accuracy**
The primary depth metric: over human-verified layer pairs, does the model order them correctly? `09_DEPTH_MODEL.md` §9.7

---

## P

**Parallax**
The differential screen motion of layers at different depths under camera translation: `Δx = f·T_x/d`. The whole reason for a depth model. `10_WORLD_3D.md` §10.3

**pHash (perceptual hash)**
A 64-bit image fingerprint robust to small changes; used for dedup and key detection.

**Plate**
A flat image layer (background painting, sky, character cutout).

**Preference head**
A small model ranking two renders by "does this land"; trained on the director's accept/reject decisions. `15_TRAINING.md` T4

**Pre-score (audio-first)**
Producing voice before picture so shot timing is built around the performance. `14_AUDIO.md` §14.1

**Proxy (3D proxy)**
A low-poly, rigged stand-in for a character used to generate depth/pose/normal conditions at difficult angles. Not meant to look good — meant to be geometrically consistent. `11_CHARACTER_SYSTEM.md` §11.8

**Pseudo-depth**
Depth labels produced by a teacher model on real frames, filtered by consistency checks.

---

## R

**Residual (reconstruction residual)**
The difference between the input frames and the re-render of the decomposed scene state. The training signal of the inverse-rendering loop.

**Restraint test**
The human test asking whether a suppressed character is "trying to hide something". The metric that separates this project from emote-maximising generators. `16_EVALUATION.md` §16.5

**Retake (diagnosed retake)**
A re-render with exactly one targeted parameter change, driven by a structured critique — not a re-roll.

**RIFE**
A fast frame-interpolation network used to go 12 → 24 fps without diffusing every frame.

**RGBA**
Red-green-blue-alpha; a layer with transparency.

---

## S

**Sakuga-42M**
A 42 M-keyframe anime dataset (CC BY-NC-SA 4.0, academic-only). Tier B: analysis and benchmarking, never shipped weights. `05_DATA_STRATEGY.md`

**Scale-shift-invariant loss (L_ssi)**
A depth loss invariant to global scale and offset, appropriate for relative depth.

**See-through**
An Apache-2.0 anime layer-decomposition project (SIGGRAPH 2026) that runs at 8 GB with NF4/blockswap. Used for layer extraction and as a depth teacher.

**Shot**
The unit of work: everything between two cuts. The database's primary key for production. `07_ANNOTATION_SCHEMA.md` §7.4

**Shot grammar**
The default beat→shot and emotion→camera rules the director uses so the output reads as anime. `13_DIRECTOR.md` §13.3

**Silence test**
Playing a scene with music muted; if it collapses, the music was doing the acting. `16_EVALUATION.md` §16.7

**SSI / SNR / δ1**
Depth metrics: scale-shift-invariant error, signal-to-noise ratio, and the fraction of pixels within 1.25× ground truth.

**Suppression**
How hard a character fights an emotion, 0–1. The project's defining axis. `08_EMOTION_MODEL.md` §8.2

**Synthetic data engine**
The 2.5D scene builder that manufactures perfectly-labelled data (exact depth, camera, expression). The strategic answer to licence and label scarcity. `05_DATA_STRATEGY.md` §5.4

---

## T

**Temporal consistency (loss)**
Flow-warped agreement between consecutive predictions; removes depth/surface crawl. `09_DEPTH_MODEL.md` §9.5

**Tier (A/B/C)**
See *Annotation tiering*.

**Training record**
A per-asset record of which model consumed it, with what target and split — the audit trail for provenance. `07_ANNOTATION_SCHEMA.md` §7.13

**Trigger token**
A unique text token bound to a character LoRA, the cheapest and most stable identity anchor.

---

## U / V

**VACE (Wan2.1 VACE 1.3B)**
A controllable video model (pose/depth/reference conditioning) small enough to run here (~5.5 GB at 480p). The most useful video tool on 6 GB. `12_GENERATION.md` §12.7

**VFR / CFR**
Variable vs constant frame rate. Ingest normalises to CFR or timestamps drift. `06_INGEST_PIPELINE.md` §6.2

**Visibility**
How much of an emotion reaches the screen: `≈ intensity·(1−suppression) + leakage`.

---

## W / Z

**Wan2.2 TI2V-5B**
A 5B video model that fits 8 GB with offload (Q5 GGUF ~3.8 GB). Best-quality video that still runs here, for hero shots only.

**Warp (2.5D warp)**
Affine/flow warping of each layer by its depth-dependent parallax offset. The motion engine of the architecture. `10_WORLD_3D.md` §10.3

**Z-buffer / depth16**
The per-pixel depth used by the renderer; `depth16` is how synthetic ground truth is stored (16-bit PNG).

---

## Symbols used in this project

| Symbol | Meaning |
|---|---|
| `d` | relative depth |
| `β` | fog density (Beer–Lambert) |
| `T(d)` | transmission `exp(−βd)` |
| `f` | focal length in pixels |
| `Δx, Δy` | screen parallax offset |
| `κ` | emotional leakage coefficient |
| `L_ssi, L_grad, L_ord, L_temporal, L_line` | depth-loss terms |
| `E1…E18` | evaluation metrics (`16_EVALUATION.md`) |
| `P1…P24` | problems (`03_PROBLEMS.md`) |
| `R1…R28` | risks (`19_RISKS.md`) |
| `T1…T7` | trained models (`15_TRAINING.md`) |

---

## Development test workflow — state at 2026-12-26

**Working state.** The runtime and test matrix use these terms; each maps to
code and a test group.

| Term | Meaning in the working code | Where |
|---|---|---|
| **nearness** | 0 = farthest, 1 = camera plane; Depth Anything's inverse depth is used without sign flip | `layers`, `plates`, `real-models` |
| **plate order** | 0 = farthest, drawn first; backplate is order 0 | `parallax`, `plates` |
| **backplate** | the key itself, opaque at nearness 0, with the solid subject core row-interpolated behind (`fill_behind`, `hole_below = 0.5`) | `plates`, `qc` |
| **matte_key** | the unenhanced cover-fit key (`fit(raw, size, mode="cover")`) that ISNet sees; never the Real-ESRGAN/sharpened delivery key | `real-pipeline`, `real-models` |
| **drop_below** | plate-build threshold (0.02): semantic regions whose nearness is below it are not emitted as separate plates | `plates`, `semantic` |
| **identity error** | difference between the zero-camera rest frame and the delivery key: mean, p99, max, hot fraction (pixels > 0.2) | `qc`, `real-pipeline` |
| **flicker** | mean / p95 / max absolute difference between consecutive sampled frames along the camera path, effects off | `qc`, `real-pipeline` |
| **invented mask** | pixels where `fill_behind` replaced the key in the backplate | `qc` |
| **exposed fill** | fraction of the frame where a moved nearer plate reveals invented backplate pixels | `qc`, `real-pipeline` |
| **shot QC** | `measure_shot` run per shot by `scene.py --qc`; exits non-zero on any threshold breach; stored as `per_shot[].qc` | `qc`, `cli` |
| **key sheet** | JSON input to `tools/keys.py` (prompts, seeds, size, steps, cfg, optional `{character}`); outputs images + `keys.json` | `cli`, `real-assets` |
| **scene edit list** | JSON input to `scene.py` with shots, camera, amp, and per-shot transition (`cut`, `dip`, `dissolve`) | `scene`, `real-assets` |
| **synthetic / real case** | named test case in `tools/testcases.py`; synthetic needs no model files, real loads `E:\am` models and keys (skips if absent) | `cli`, all groups |
| **skip vs fail** | a real case with missing files reports `skip`; an assertion breach reports `fail` and exits non-zero | `testcases.py` |

**What verifies this document.**

- Every term in the table is asserted by the named group beside it. The
  original production/anime vocabulary in the rest of this glossary is
  unchanged and is not code-tested.

### Test workflow (common to all 25 documents)

The plan in this document is checked against the running code by one named
matrix, `engine/tools/testcases.py`. Measured on the build machine
(Windows, RTX 3050 Laptop 6 GB, `E:\am\.venv`, Python 3.11.9, ONNX Runtime
1.24.4 DirectML, no PyTorch) on 2026-12-26: **176 cases, 176 passed, 0 skipped,
0 failed** — 149 synthetic cases in ~6 s (no model files, no GPU needed) and 27
real-model cases in ~62 s total with `--real`.

```bat
:: fast gate: 149 synthetic cases, no model files
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py

:: full gate on this machine: adds 27 real-model cases on E:\am
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --real ^
  --json E:\am\work\tests\report.json

:: one group / only real / list / tracebacks / keep scratch files
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --group qc --verbose
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --real-only
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --list
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --keep

:: legacy 60-check regression gate (also a case in the `cli` group)
E:\am\.venv\Scripts\python.exe engine\tools\selftest.py
```

Groups: synthetic `image_ops` 9, `camera` 11, `parallax` 20, `atmosphere` 20,
`layers` 10, `tokenizer` 1, `ddim` 3, `semantic` 17, `plates` 14, `identity` 5,
`qc` 8, `scene` 14, `render` 10, `cli` 7 (149); real `real-assets` 7,
`real-models` 10, `real-pipeline` 10 (27). Every case prints its measured
value; a case whose models or keys are missing reports `skip` instead of
`fail`; the runner exits non-zero on any failure. The synthetic suite is the
commit gate; `--real` is the gate for pipeline changes on this machine. Full
details and the bugs the matrix caught are in `engine/README.md` and
`25_BUILD_LOG.md` §16.
