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
