# 07 — Annotation Schema

The schema is the contract between the data engine, the models, the director and the evaluator. It is intentionally verbose: a shot that can be fully described can be fully re-made, scored and learned from.

All objects are JSON. Bulk annotations are mirrored to Parquet for training. Every object carries `schema_version`.

## 7.1 Hierarchy

```
source (a video file)
└── episode / film
    └── scene            # one place + one continuous time
        └── shot         # between two cuts
            ├── frame    # sampled stills
            ├── layer    # RGBA plates with depth
            ├── character_track
            ├── camera_track
            ├── emotion_event (per character, per span)
            ├── performance (curves)
            ├── audio_segment
            └── dialogue_line
```

## 7.2 `source`

```json
{
  "schema_version": "1.0",
  "source_id": "src_0007",
  "title": "Example Drama — Ep 03",
  "show_id": "show_002",
  "uri": "data/source/src_0007/raw.mp4",
  "sha256": "9f2c…",
  "duration_s": 1420.5,
  "fps": 23.976,
  "resolution": [1920, 1080],
  "language": "ja",
  "licence": "CC-BY-NC-4.0",
  "licence_url": "https://…",
  "tier": "B",
  "permitted_uses": ["research", "benchmark"],
  "prohibited_uses": ["commercial_model", "redistribution"],
  "attribution": "…",
  "acquired_at": "2026-12-10T09:00:00Z",
  "notes": ""
}
```

## 7.3 `scene`

```json
{
  "scene_id": "sc_0007_003",
  "source_id": "src_0007",
  "shot_ids": ["sh_0007_0031", "sh_0007_0032"],
  "place": "classroom_afternoon",
  "interior": true,
  "time_of_day": "late_afternoon",
  "weather": "clear",
  "season": "spring",
  "characters": ["chr_aoi", "chr_ken"],
  "dramatic_function": "reversal",
  "emotional_arc": ["calm", "unease", "hurt"],
  "summary": "Aoi realises Ken already knew; she says nothing and leaves."
}
```

## 7.4 `shot`

```json
{
  "shot_id": "sh_0007_0032",
  "source_id": "src_0007",
  "scene_id": "sc_0007_003",
  "t_in": 412.30,
  "t_out": 424.05,
  "frames": 282,
  "fps": 23.976,
  "scale": "medium",
  "angle": "eye_level",
  "camera_move": "slow_push_in",
  "camera_notes": "starts at MS, ends at MCU; no cut",
  "composition": "rule_of_thirds_left",
  "focus": "character",
  "lighting": "window_key_right",
  "weather": "clear",
  "atmosphere": {"fog": 0.0, "dust": 0.15, "bloom": 0.1},
  "characters": ["chr_aoi"],
  "layers": ["ly_1", "ly_2", "ly_3"],
  "dialogue_ids": ["dlg_0007_0142"],
  "tags": ["silence", "hold", "reaction"],
  "keyframe_ids": ["kf_0032_00", "kf_0032_01"],
  "annotator": "human:me",
  "human_verified": true,
  "created_at": "2026-12-11T12:00:00Z"
}
```

### Allowed values

| Field | Values |
|---|---|
| `scale` | `extreme_close`, `close`, `medium_close`, `medium`, `full`, `wide`, `extreme_wide`, `insert` |
| `angle` | `low`, `eye_level`, `high`, `bird`, `dutch` |
| `camera_move` | `static`, `pan_left`, `pan_right`, `tilt_up`, `tilt_down`, `push_in`, `pull_out`, `track`, `handheld`, `rack_focus`, `parallax_drift` |
| `dramatic_function` | `establish`, `reveal`, `reaction`, `decision`, `reversal`, `transition`, `aftermath`, `intimacy`, `isolation` |

## 7.5 `frame`

```json
{
  "frame_id": "fr_0007_0032_0121",
  "shot_id": "sh_0007_0032",
  "index": 121,
  "t": 5.045,
  "path": "data/frames/src_0007/sh_0007_0032/f_000121.jpg",
  "is_key": true,
  "phash": "f3a1c07b9e2d4411",
  "blur_var": 212.4,
  "mean_luma": 96.2,
  "text_area": 0.0,
  "face_count": 1,
  "qc": "pass"
}
```

## 7.6 `layer`

Layers are the foundation of everything (motion, parallax, atmosphere, occlusion). Order 0 = nearest.

```json
{
  "layer_id": "ly_0007_0032_1",
  "shot_id": "sh_0007_0032",
  "order": 1,
  "kind": "character",
  "character_id": "chr_aoi",
  "rgba_path": "data/layers/sh_0007_0032/l1_char.png",
  "depth_kind": "map",
  "depth_path": "data/layers/sh_0007_0032/depth16.png",
  "depth_min": 1.8,
  "depth_max": 2.4,
  "parallax_factor": 1.0,
  "occludes": ["ly_2"],
  "source": "see-through|synthetic|manual",
  "confidence": 0.82
}
```

`kind` ∈ `character`, `character_part` (hair, eyes, mouth — for rigging), `midground`, `background`, `sky`, `effect` (rain, dust, light shaft), `ui`.

**Layering rules for reconstruction:**
- A character is always its own layer, even if it occludes nothing.
- Hair that crosses the face is a separate part layer if the shot will be re-posed.
- Sky is a layer, never painted into the background plate — it moves the most under parallax.
- Effects are separate and additive; never baked into the background.

## 7.7 `camera_track`

Camera is expressed in **layer space**, not world space, because we never solve world space.

```json
{
  "shot_id": "sh_0007_0032",
  "model": "2.5d_parallax",
  "keys": [
    {"t": 0.00, "pan_x": 0.0,  "pan_y": 0.0,  "zoom": 1.00, "roll": 0.0, "focus_depth": 2.0},
    {"t": 6.00, "pan_x": 12.0, "pan_y": -2.0, "zoom": 1.06, "roll": 0.0, "focus_depth": 2.0},
    {"t": 11.75,"pan_x": 26.0, "pan_y": -4.0, "zoom": 1.16, "roll": 0.0, "focus_depth": 2.0}
  ],
  "easing": "ease_in_out",
  "parallax_strength": 0.35,
  "max_disocclusion": 0.08
}
```

`pan_x/pan_y` are in pixels at 640-wide reference; `zoom` is a multiplier; `max_disocclusion` is the fraction of frame area the camera is allowed to reveal (see `10_WORLD_3D.md` §6).

## 7.8 `character_track`

```json
{
  "track_id": "trk_0032_aoi",
  "shot_id": "sh_0007_0032",
  "character_id": "chr_aoi",
  "keys": [
    {"t": 0.0, "bbox": [210, 84, 402, 330], "face_cx": 0.46, "face_cy": 0.31,
     "face_scale": 0.29, "yaw": 12, "pitch": -3, "occluded": false}
  ],
  "embedding": [0.013, -0.22, "…"],
  "identity_confidence": 0.91,
  "speaking": true
}
```

## 7.9 `emotion_event` — the core object

```json
{
  "event_id": "emo_0007_0032_01",
  "shot_id": "sh_0007_0032",
  "scene_id": "sc_0007_003",
  "character_id": "chr_aoi",
  "t0": 1.20,
  "t1": 8.90,
  "emotion": "hurt",
  "blend": {"grief": 0.35, "anger": 0.15},
  "intensity": 0.62,
  "suppression": 0.70,
  "visibility": 0.35,
  "context": "she has just understood that he knew",
  "trigger": "line_dlg_0007_0142",
  "cues_facial": ["brow_inner_up", "lower_lid_raise", "gaze_down_away",
                  "mouth_corner_tight", "blink_hold"],
  "cues_body": ["shoulders_drop", "hand_still", "head_turn_away_slow"],
  "cues_breath": ["inhale_hold_exhale_slow"],
  "voice": {"volume": 0.35, "pitch_shift": -0.12, "rate": 0.8,
            "tremor": 0.2, "pause_before_s": 0.7},
  "transition": {"from": "calm", "to": "hurt", "style": "suppressed_slow",
                 "onset_s": 1.4, "hold_s": 4.2, "release_s": 2.1},
  "camera_cue": "slow_push_in",
  "sound_cue": "music_dropout",
  "annotator": "human:me",
  "confidence": 0.8,
  "notes": "She never cries. The restraint is the point."
}
```

### Field semantics

| Field | Range | Meaning |
|---|---|---|
| `intensity` | 0–1 | How strongly the emotion is *felt* |
| `suppression` | 0–1 | How much the character tries to hide it |
| `visibility` | 0–1 | How much is visible on screen (≈ intensity × (1 − suppression) + leakage) |
| `onset_s` / `hold_s` / `release_s` | seconds | The shape of the performance |
| `style` | enum | `explosive`, `suppressed_slow`, `flicker`, `frozen`, `delayed`, `masked` |
| `confidence` | 0–1 | Annotator's certainty |

**Why suppression is a first-class field:** it is the difference between anime drama and a emoji. A 0.9-intensity grief at 0.85 suppression is a character holding it together — the most valuable and most commonly generated-wrong moment in the medium.

## 7.10 `performance` (curves, for generation)

Emotion events are *semantic*. Performance curves are *executable*.

```json
{
  "shot_id": "sh_0007_0032",
  "character_id": "chr_aoi",
  "fps": 12,
  "curves": {
    "brow_inner":     [{"t":0.0,"v":0.05},{"t":1.2,"v":0.30},{"t":4.0,"v":0.45},{"t":8.9,"v":0.25}],
    "lid_lower":      [{"t":0.0,"v":0.10},{"t":1.2,"v":0.35},{"t":8.9,"v":0.20}],
    "gaze_x":         [{"t":0.0,"v":0.0},{"t":1.4,"v":-0.35},{"t":8.9,"v":-0.30}],
    "gaze_y":         [{"t":0.0,"v":0.0},{"t":1.4,"v":0.42},{"t":8.9,"v":0.45}],
    "mouth_open":     [{"t":0.0,"v":0.0},{"t":8.9,"v":0.0}],
    "mouth_corner":   [{"t":0.0,"v":0.0},{"t":2.0,"v":-0.25},{"t":8.9,"v":-0.30}],
    "head_yaw":       [{"t":0.0,"v":0.10},{"t":2.6,"v":0.55},{"t":8.9,"v":0.60}],
    "shoulder_tension":[{"t":0.0,"v":0.4},{"t":1.2,"v":0.65},{"t":6.0,"v":0.35}],
    "breath_amp":     [{"t":0.0,"v":1.0},{"t":1.2,"v":1.4},{"t":4.0,"v":0.5},{"t":8.9,"v":0.6}],
    "blink_rate":     [{"t":0.0,"v":1.0},{"t":1.2,"v":0.3},{"t":8.9,"v":0.5}]
  },
  "interp": "bezier",
  "holds": [{"t0": 4.2, "t1": 6.4, "reason": "silence, no movement"}]
}
```

`holds` are essential. Anime stillness is authored, not an absence of animation.

## 7.11 `dialogue_line` and `audio_segment`

```json
{
  "dialogue_id": "dlg_0007_0142",
  "shot_id": "sh_0007_0032",
  "speaker": "chr_ken",
  "t_in": 1.05, "t_out": 4.40,
  "text": "You already knew, didn't you.",
  "language": "en",
  "original_text": "知ってたんでしょ。",
  "word_times": [{"w":"You","s":1.05,"e":1.32,"p":0.98}],
  "emotion": "guilt", "intensity": 0.5, "suppression": 0.4,
  "delivery": {"volume": 0.5, "rate": 0.95, "tremor": 0.05, "pause_after_s": 0.6}
}
```

```json
{
  "seg_id": "aud_0007_0032_mus",
  "shot_id": "sh_0007_0032",
  "kind": "music",
  "t_in": 0.0, "t_out": 11.0,
  "path": "data/audio/src_0007/music.wav",
  "mood": ["melancholic", "restrained"],
  "tempo": 68, "key": "A minor",
  "entry": "fade_in_1.5s", "exit": "dropout_at_8.9",
  "notes": "the dropout is the beat; music must not return until the next scene"
}
```

`kind` ∈ `dialogue`, `music`, `ambience`, `sfx`, `silence`.

## 7.12 `continuity_state`

Per scene, the ground truth the shot must match:

```json
{
  "scene_id": "sc_0007_003",
  "place_id": "classroom_afternoon",
  "time_of_day": "late_afternoon",
  "weather": "clear",
  "light_direction": "window_right",
  "wardrobe": {"chr_aoi": "winter_uniform", "chr_ken": "winter_uniform"},
  "props": [{"id": "note", "owner": "chr_ken", "state": "in_pocket"}],
  "injuries": {},
  "emotional_state": {"chr_aoi": "hurt", "chr_ken": "guilt"},
  "knowledge": {"chr_aoi": ["ken_knew"], "chr_ken": ["aoi_knows"]},
  "previous_scene": "sc_0007_002",
  "next_scene": "sc_0007_004"
}
```

The `knowledge` map is what stops the director from writing a line where a character references something they cannot know. It is cheap and it catches the most embarrassing class of error in a 30-minute film.

## 7.13 `training_record`

Every model consumption of an asset:

```json
{
  "record_id": "tr_000921",
  "task": "depth",
  "asset_id": "fr_0007_0032_0121",
  "inputs": {"image": "…/f_000121.jpg"},
  "targets": {"depth": "…/depth16.png", "source": "synthetic_gt"},
  "tier": "A",
  "split": "train",
  "pipeline_version": "depth-ds-v0.3",
  "human_verified": false
}
```

## 7.14 Annotation workflow (how 500 clips actually get labelled)

1. **Auto-prefill.** Run the VLM + prosody + face cues to fill every field with a guess and a confidence.
2. **Human pass 1 — cues only.** The annotator ignores the emotion word and marks what is *visible*: brows, gaze, mouth, hands, breath, camera, sound. ~90 s per clip.
3. **Human pass 2 — interpretation.** With cues on screen, choose emotion + blend + intensity + suppression + transition. ~60 s per clip.
4. **Human pass 3 — boundaries.** Trim `t0`/`t1` to the actual performance, not the shot. ~30 s per clip.
5. **Agreement check.** 10% double-annotated. Compute Cohen's κ per field. Fields below 0.5 are dropped from training and flagged in the schema as `experimental`.

Budget: **~3–4 minutes per clip**, so 500 clips ≈ 30 hours. That is the price of the project's core asset. Do it in blocks of 25 with breaks; annotation quality collapses after 90 minutes.

## 7.15 Machine-checkable validation rules

Run on every write; reject the object if any fails.

| Rule | Check |
|---|---|
| Time sanity | `0 ≤ t0 < t1 ≤ shot.duration` |
| Layer order | unique `order` values, contiguous from 0 |
| Character reference | every `character_id` exists in registry |
| Cue vocabulary | every cue is in the controlled list (closed vocabulary, versioned) |
| Blend sum | `sum(blend.values()) ≤ 1.0` |
| Visibility consistency | `visibility ≈ intensity×(1−suppression) ± 0.25` (warn only) |
| Transition continuity | previous event's `to` == this event's `from`, or a documented jump cut |
| Dialogue overlap | two speakers may not occupy the same interval unless `overlap: true` |
| Camera disocclusion | `max_disocclusion ≤ 0.10` for reconstructed shots |
| Provenance | `tier`, `licence`, `source_id` present and valid |
| Split integrity | no `show_id` appears in two splits |

## 7.16 Versioning

- `schema_version` on every object; migrations are scripts, never manual edits.
- The **cue vocabulary** is versioned separately (`cues_v3.json`) because changing it invalidates labels.
- If a label changes meaning, create a new field. Never silently redefine one — six months of training data will become noise and you will not notice for weeks.

---

## Development test workflow — state at 2026-12-26

**Working state.** No annotation database, JSON Schema or validator exists in
`engine/`. The only structured contracts that are implemented and tested are
two JSON files:

- **Scene edit list** (`engine/examples/scene_example.json`): `size`, `fps`,
  default `transition`, `dip_colour`, `layers`, `sharpen`, `fog`, `dust`,
  `grain`, `tile`, and `shots[]` with `image`, `seconds`, `camera`, `amp` and
  an optional per-shot `transition` (`cut`, `dip` + seconds, `dissolve` +
  seconds, or a bare number meaning a dissolve).
- **Key sheet** (`engine/examples/keys_example.json`): `size`, `steps`,
  `cfg`, `negative`, optional `character` (`name`, `seed`, `description`),
  and `keys[]` with `file`, `seed`, `prompt`; output manifest `keys.json`.

Shot-level, frame-level, layer-level and emotion-event annotations described
in this document are specification only. Performance-curve and cue-vocabulary
fields are not read by any code.

**What verifies this document.**

- `scene` (14 cases): transition parsing (case-insensitive kinds, bare
  numbers, zero/negative as cut, unknown kind rejected), layout arithmetic
  (cuts end to end, dip half/half without overlap, dissolve overlap, rejects
  dissolve ≥ shot or dip half > shot), mixed timeline hand calculation, and
  the weight/background convex combination sampled over 601 times.
- `render` rejects shots of mismatched delivery size before encoding.
- `real-assets` confirms `scene_example.json` still describes the 19.5 s
  four-shot scene with `[dip, cut, dip]` transitions and `keys_example.json`
  resolves prompts and seeds to the recorded manifest.
- Not covered: the annotation schema itself.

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
