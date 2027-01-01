# 04 — Architecture

## 4.1 The shape of the system

```
                    ┌──────────────────────────────────────────────┐
                    │                  SOURCE                      │
                    │  licensed video · commissioned art · self-    │
                    │  generated · research datasets (tiered)       │
                    └───────────────────┬──────────────────────────┘
                                        │
                              ┌─────────▼─────────┐
                              │   data_engine      │  ffmpeg, shots, frames,
                              │   (ingest)         │  audio, hashes, licence
                              └─────────┬─────────┘
                                        │  manifest (Parquet/JSONL)
        ┌───────────────────────────────┼───────────────────────────────┐
        │                               │                               │
┌───────▼────────┐            ┌─────────▼─────────┐          ┌──────────▼────────┐
│  intelligence  │            │  reconstruction    │          │   annotation      │
│                │            │                    │          │                   │
│ faces/landmarks│            │ layer decompose    │          │ cue labels        │
│ segmentation   │            │ depth (own model)  │          │ emotion events    │
│ pose           │            │ camera solve       │          │ dialogue align    │
│ emotion read   │            │ atmosphere params  │          │ human QA          │
└───────┬────────┘            └─────────┬─────────┘          └──────────┬────────┘
        │                               │                               │
        └───────────────┬───────────────┴───────────────┬───────────────┘
                        │                               │
              ┌─────────▼─────────┐           ┌─────────▼─────────┐
              │    world_model     │           │     training      │
              │  characters        │           │  depth · critic   │
              │  environments      │           │  identity · reward│
              │  timeline/events   │           └─────────┬─────────┘
              │  continuity state  │                     │
              └─────────┬─────────┘                     │
                        │                               │
              ┌─────────▼─────────┐                     │
              │     director       │◄────────────────────┘
              │  beat sheet        │
              │  shot list         │
              │  performance curves│
              │  retake decisions  │
              └─────────┬─────────┘
                        │  shot spec (JSON)
              ┌─────────▼─────────────────────────────────────┐
              │                generation                      │
              │  keyframe image gen · 2.5D warp · interpolate  │
              │  layer composite · atmosphere · upscale        │
              └─────────┬─────────────────────────────────────┘
                        │
              ┌─────────▼─────────┐        ┌──────────────────┐
              │     production     │◄───────┤      audio        │
              │  edit · grade · QC │        │ TTS · lip · music │
              └─────────┬─────────┘        └──────────────────┘
                        │
                    FILM / SCENE
```

Nine modules, one direction of data flow, one shared state store. No module calls another's internals; everything passes through the contracts in §4.4.

## 4.2 Modules and their single responsibility

| Module | Owns | Must never do |
|---|---|---|
| `data_engine` | Bytes → structured records. Licences, hashes, shots, frames, audio. | Interpret emotion or aesthetics |
| `intelligence` | Perception: face, landmark, mask, pose, depth-cue, emotion read | Generate images |
| `reconstruction` | Frames → layers + depth + camera + atmosphere params | Decide what the shot should be |
| `annotation` | Cue labels, emotion events, dialogue timing, human QA | Train models |
| `world_model` | Persistent truth: characters, places, timeline, state | Render |
| `training` | Dataset assembly, training, evaluation, checkpoints | Serve production |
| `director` | Intent: beats, shots, performance, retakes | Touch pixels directly |
| `generation` | Shot spec → rendered frames | Change the spec |
| `production` | Assembly, grade, sound mix, delivery | Invent content |

**Why this split:** each module is replaceable. If the depth model improves, only `reconstruction` changes. If a better TTS appears, only `audio` changes. On a one-person project, replaceability is survival.

## 4.3 The inverse-rendering loop (the "reverse generation" idea, made precise)

The original brief asks for training "using reverse video generation". Here is the formal version, which is both implementable and useful.

For any shot we define a **scene state**:

```
S = ( {L_i, d_i, α_i}, K, P, T, A, G )
```

| Symbol | Meaning |
|---|---|
| `L_i` | RGBA layer images (character parts, midground, background, effects) |
| `d_i` | depth of each layer (a scalar for a flat plate, a map for a deforming layer) |
| `α_i` | per-layer opacity/animation mask (for hair, cloth) |
| `K` | camera path: per-keyframe pan/tilt/zoom/roll in layer space |
| `P` | performance curves: per-character expression/pose/breath over time |
| `T` | timing: which keys are held, on twos/threes, cut points |
| `A` | audio: dialogue lines with times, music cues, ambience |
| `G` | global look: palette, grain, bloom, LUT |

A **renderer** `R(S)` produces frames. A **decomposer** `D(frames)` estimates `S`.

The training signal is the reconstruction residual:

```
L_recon = || R(D(x)) - x ||_1 + λ_p * perceptual(R(D(x)), x) + λ_t * temporal(R(D(x)), x)
```

This is analysis-by-synthesis. It matters because:

1. **It teaches the decomposer what the renderer needs**, not what a human thinks is pretty.
2. It gives a *self-supervised* objective on unlimited anime — no labels required.
3. Because `R` is differentiable-ish (differentiable warping + depth-aware compositing), gradients flow into depth and layer estimates.
4. It is cheap: rendering 12 keys and warping is milliseconds, so thousands of residual evaluations per hour are possible.

The failure mode is **degenerate solutions** (all depth equal, layers collapsed into one). That is fixed with three specific constraints, detailed in `09_DEPTH_MODEL.md` §5: layer-ordering supervision, parallax consistency, and an edge/line preservation term.

This is where the phrase "reverse video generation" becomes engineering rather than metaphor.

## 4.4 Data contracts

Everything is JSON on disk (readable, diffable, debuggable) and mirrored to Parquet for bulk training. The canonical objects:

```
source        {source_id, uri, sha256, licence, tier, duration, fps, resolution, language}
shot          {shot_id, source_id, t_in, t_out, scale, angle, camera_move, layers[], characters[]}
frame         {frame_id, shot_id, t, path, phash, blur, exposure, is_key}
character     {character_id, name, refs[], embedding, lora, layer_psd, rig}
layers[]      {layer_id, kind, rgba_path, depth, order, parallax}
camera_track  {shot_id, keys[{t, pan, tilt, zoom, roll, focus_depth}]}
emotion_event {event_id, character_id, t0, t1, emotion, blend, intensity, suppression,
               cues_facial[], cues_body[], voice{}, transition{}, camera_cue, sound_cue}
performance   {character_id, curves[{param, keys[{t, value, interp}]}]}
audio_seg     {seg_id, shot_id, t_in, t_out, kind, path, transcript, speaker, emotion}
continuity    {scene_id, place, time_of_day, wardrobe{}, props[], knowledge{}, injuries{}}
```

Full schemas and a worked 12-second example: `07_ANNOTATION_SCHEMA.md`.

## 4.5 State store

**One SQLite database is enough for the pilot, and Postgres is a later concern.** Do not start with Postgres; you will spend a week on it and gain nothing at 40 hours of footage.

```
data/anime_mind.db          # SQLite, WAL mode
data/manifests/*.parquet    # bulk annotations for training
data/vectors/               # face + scene embeddings (FAISS/npz)
data/media/
  source/<source_id>/       # originals (deletable after extraction)
  frames/<source_id>/<shot_id>/*.jpg
  layers/<shot_id>/         # rgba png + depth npy/png
  audio/<source_id>/        # stems + dialogue wav
  generated/<film_id>/<shot_id>/
work/                       # scratch, safe to delete
```

Every table row carries `created_by`, `model_version`, `annotator`, `created_at`. If a label cannot be traced to a version, it is not a label, it is a rumour.

## 4.6 The production request: "make me a shot"

This is the end-to-end contract. One function, one JSON in, one JSON out.

```python
def direct_shot(spec: ShotSpec, world: WorldState) -> ShotResult:
    """
    spec: intent only - beat, characters, place, scale, duration, emotion arc
    world: persistent assets - character sheets, LoRAs, environment plates
    returns: frames + audio + report(critique, metrics, reject_reason)
    """
```

Internally:

| Step | Module | Output |
|---|---|---|
| 1. Resolve intent | `director` | concrete shot list, camera, performance curves |
| 2. Fetch assets | `world_model` | character refs + LoRA, environment plate, props |
| 3. Build layout | `reconstruction` | layer plan (which layers, depth ordering, parallax budget) |
| 4. Keyframe | `generation` | 8–12 key images at 640×360, identity-gated |
| 5. Decompose | `reconstruction` | per-key RGBA layers + depth (own model) |
| 6. Animate | `generation` | 2.5D warp per layer, 12 fps, then RIFE to 24 |
| 7. Composite | `generation` | atmosphere, fog, bloom, grain, LUT |
| 8. Audio | `audio` | TTS aligned, lip shapes, music cue, ambience |
| 9. Critique | `training` | identity, flicker, emotion match, sync, aesthetic |
| 10. Decide | `director` | accept / retake with a *specific* diff |

Step 10 is the part that makes this a production system. The retake must be a **diagnosis** ("identity dropped in keys 4–6, regenerate with ref weight 0.9"), not a coin flip.

## 4.7 Fallback ladder

Every stage has a degraded path so the pipeline never hard-fails:

| Stage | Primary | Fallback 1 | Fallback 2 |
|---|---|---|---|
| Keyframe | SDXL + char LoRA | SD1.5 anime + LoRA | reuse a prior keyframe, repaint |
| Depth | own model | Video Depth Anything | layer order only (no per-pixel depth) |
| Layers | See-through decomposition | segmentation mask only | 2-layer split (char / bg) |
| Motion | 2.5D warp | optical-flow warp | hold frame (limited animation) |
| Interp | RIFE | x2 duplicate on twos | keep 12 fps |
| Video gen | none needed | Wan2.2 5B for one hero shot | still + parallax |
| Emotion critic | trained model | heuristic (cue presence) | human review |
| Audio | TTS + generated music | TTS + silence | silence + text card |

A film made entirely of fallback level 1 is still a film. That is the point.

## 4.8 Repo layout (when code starts)

```
anime-mind/
├── data_engine/        video_import/ license/ scenes/ frames/ audio/ validate/
├── intelligence/       faces/ seg/ pose/ emotion_read/ shot_classify/
├── reconstruction/     layers/ depth/ camera/ atmosphere/
├── annotation/         schemas/ labeler/ qa/
├── world_model/        characters/ environments/ timeline/ continuity/
├── director/           beats/ shots/ performance/ critique/
├── generation/         image/ warp/ interp/ composite/ upscale/
├── audio/              tts/ lipsync/ music/ mix/
├── training/           datasets/ configs/ loops/ eval/ checkpoints/
├── production/         assemble/ grade/ deliver/
├── models/             (weights, git-ignored)
├── configs/            yaml per stage
├── scripts/            one-command pipelines
└── docs/               this folder
```

Rule: **no module imports another module's internals.** Cross-module calls go through `contracts.py` (dataclasses) and files. This keeps the dependency graph acyclic and lets you delete a module without breaking the rest.

## 4.9 What is deliberately centralised

Two things are shared by everything and must be designed once:

1. **The clock.** All timing in seconds (float) and frames (int), never mixed. A shot knows its fps, its key times, and its audio offsets in the same unit. Mixing units is the most common source of drift in generative video pipelines.
2. **The identity registry.** One table of characters with reference images, embeddings, LoRAs and licence. Everything that renders a character reads from it. No ad-hoc prompts.

## 4.10 Complexity budget

A hard rule to keep this finishable:

- **Maximum 9 modules, maximum ~6 files each.**
- Any new capability must attach to an existing module or replace one, not add a tenth.
- Any file over 400 lines is split or deleted.
- Any script that cannot be re-run from scratch on a clean machine in under 10 minutes is not allowed to be load-bearing.

The project dies from sprawl long before it dies from lack of models.

---

## Development test workflow — state at 2026-12-26

**Working state.** What exists in `engine/anime_mind` and runs today:
`image_ops`, `camera`, `parallax`, `atmosphere`, `layers` (depth-band
fallback), `semantic` (SegFormer regions), `plates` (semantic split +
row-fill), `matte` (ISNet), `onnx_depth`, `upscale`, `interp` (RIFE, unused),
`clip_bpe`, `sd15`, `shot`, `scene`, `render`, `qc`, `identity`. Entry points:
`engine/scene.py`, `engine/demo_still.py`, `engine/tools/{keys,sheet,selftest,testcases}.py`.
Not implemented: the data engine / ingest pipeline, annotation store, emotion
critic, director/retake loop, training loop, audio.

Implemented data contracts:

- **Scene edit list** (`engine/examples/scene_example.json`): size, fps,
  transition default, dip colour, layers, sharpen, fog, dust, grain, tile,
  and `shots[]` with image, seconds, camera, amp, optional transition.
- **Key sheet** (`engine/examples/keys_example.json`): size, steps, cfg,
  negative, optional character block, `keys[]` with file, seed, prompt.
- **Manifests:** `keys.json` beside generated images (prompt, negative, steps,
  cfg, size, seed, timings, providers, file, wall time) and
  `<out>_metrics.json` beside an encoded scene (timeline, per-shot build
  stats, optional QC report, render throughput).

The request path in §4.6 is implemented only as the literal pipeline:
`Shot.build` → `scene.render_scene`; there is no planner producing the edit
list. Every module boundary above is exercised by the matrix.

**What verifies this document.**

- `image_ops`, `camera`, `parallax`, `atmosphere`, `layers`, `semantic`,
  `plates`, `identity`, `qc`, `scene`, `render` test the modules in
  isolation; `real-assets`, `real-models`, `real-pipeline` test the installed
  model path end to end; `cli` tests the entry points and `selftest.py`.
- `render` asserts that `render_scene` writes both the MP4 and
  `<out>_metrics.json`, with the documented keys.
- `real-assets` asserts the example scene still resolves to 19.5 s over four
  shots with transitions `[dip, cut, dip]`.
- Not covered: the planned data-engine/trainer modules, because they do not
  exist.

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

## 4.11 Current runtime module map

The design above describes the target nine-module system. The checked-in engine is a smaller,
working slice of that design. Its dependency direction is deliberately visible in this map:

```mermaid
flowchart LR
    keys["tools/keys.py\nkeyframe inputs"] --> sd15["anime_mind/sd15.py\nSD1.5 key generation"]
    sd15 --> shot["anime_mind/shot.py\nshot configuration"]
    shot --> plates["anime_mind/plates.py\nmatte and semantic layers"]
    plates --> render["anime_mind/render.py\ncomposite and encode"]
    render --> scene["anime_mind/scene.py\ntimeline and transitions"]
    scene --> run["run_all.py\nend-to-end command"]
    depth["onnx_depth.py"] --> plates
    camera["camera.py"] --> render
    atmosphere["atmosphere.py"] --> render
    qc["qc.py"] --> run
```

| Runtime step | Entry point | Input | Output |
|---|---|---|---|
| Key generation | `engine/tools/keys.py` and `anime_mind/sd15.py` | prompt sheet and seeds | keyframe PNGs plus `keys.json` |
| Shot setup | `anime_mind/shot.py` | keyframe and scene settings | validated shot specification |
| Layer extraction | `anime_mind/plates.py`, `matte.py`, `semantic.py`, `onnx_depth.py` | a keyframe | ordered RGBA plates and depth maps |
| Camera and atmosphere | `camera.py`, `parallax.py`, `atmosphere.py` | plates and camera path | composited frames |
| Rendering | `render.py` | composited frames | encoded shot/video frames |
| Timeline assembly | `anime_mind/scene.py` | shot outputs and transitions | final scene timeline |
| Quality gate | `qc.py` from `run_all.py` | rendered shots | pass/fail metrics in `scene_metrics.json` |

The arrows describe data flow, rather than Python imports. A stage should consume the contract
from the previous stage and write its own artifact so that a failed quality gate can be inspected
without rerunning the entire pipeline.
