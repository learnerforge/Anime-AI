# 14 — Audio and Voice

Half of a performance is sound. A perfectly animated grief beat with a cheerful cue reads as comedy, and a flat line delivery destroys a good face.

This document defines the audio chain, the tools that fit on this machine, and the rules that make synthetic audio feel acted rather than generated.

## 14.1 Audio-first workflow

Anime has two production orders: *post-scored* (picture first, voice later) and *pre-scored* (voice first, picture timed to it). For a generative pipeline, **pre-score every dialogue scene**.

```
1. Write the line
2. Generate the voice with the target emotion and timing
3. Measure the timing (word-level)
4. Build the shot durations around the voice
5. Animate the face to the voice
6. Score music around the silences
```

This removes an entire class of failure (lip sync drift, rushed lines, shots that are 0.4 s too short) at zero cost. It is also how most TV anime is actually produced.

## 14.2 Voice generation

| Engine | Licence | Emotion control | Fit on 6 GB | Verdict |
|---|---|---|---|---|
| **IndexTTS-2** | check repo (research/commercial terms vary by version) | yes — separate emotion from timbre, 8 emotion directions | yes (~2–3 GB) | **primary**: zero-shot clone + emotion |
| **Chatterbox** | MIT | emotion exaggeration parameter | yes | good fallback; note upstream is retired research as of 2026, so pin a version |
| **Kokoro** | Apache-2.0 | limited | very light | fast drafts, narration |
| **Qwen3-TTS** | check card | streaming, 3 s clone | yes (small variant) | evaluate; good for long-form |
| **XTTS v2** | CPML (non-commercial) | limited | yes | **do not ship** |

**Primary: IndexTTS-2** because it separates emotion from timbre — exactly the axis this project needs (same voice, different performance). Keep Chatterbox as a fallback for English.

### Voice assets

- One reference clip per character, 12–20 s, clean, neutral emotion, consistent mic distance.
- Synthetic voices only, or voices with written consent. Never clone a real actor (`20_LEGAL_ETHICS.md`).
- Store `voice_id`, reference file hash, engine and version with the character card.

### Emotion → prosody mapping

This is the bridge from `08_EMOTION_MODEL.md` to audio. It is a table, not a model.

| Emotion | Rate | Pitch | Volume | Tremor | Pauses |
|---|---|---|---|---|---|
| joy | 1.05–1.15× | +1–3 st | +2 dB | 0.0 | short |
| sadness | 0.75–0.9× | −2 st | −4 dB | 0.0–0.1 | long, mid-sentence |
| grief (suppressed) | 0.8× | −3 st | −6 dB | 0.3 | very long, after the line |
| anger (low) | 0.9× | −1 st | +2 dB | 0.05 | clipped |
| anger (high) | 1.15× | +2 st | +5 dB | 0.15 | minimal |
| fear | 0.95× | +2 st | −2 dB | 0.35 | broken |
| surprise | 1.2× | +4 st | +3 dB | 0.0 | one sharp stop |
| embarrassment | 0.85× | +0.5 st | −5 dB | 0.2 | hesitant |
| shame | 0.8× | −2 st | −5 dB | 0.1 | trailing off |
| determination | 0.95× | −1 st | +2 dB | 0.0 | none — steady |
| longing | 0.85× | −1 st | −4 dB | 0.1 | long before |
| relief | 0.9× | −1 st | −3 dB | 0.05 | exhale first |

Suppression scales all deviations toward zero **except tremor and pauses**, which increase. That is what "holding it in" sounds like.

## 14.3 Timing

Word-level timings come from Whisper on the *generated* audio (not the script) — never trust estimated durations.

```
line → audio.wav → faster-whisper (word_timestamps) → [{w, s, e}]
```

Then:

- line duration = last word end − first word start
- lead-in silence ≥ 0.25 s (a line that starts immediately feels pasted)
- tail silence ≥ 0.4 s for emotional lines (this is where the performance lands)
- if a shot's planned duration is shorter than the line, **change the shot**, never speed the line

## 14.4 Lip sync (deliberately coarse)

Anime mouths move on twos with 3–5 shapes. Photoreal lip sync looks wrong and costs 18 GB of VRAM.

### Shape set

| Shape | Mouth |
|---|---|
| `A` | closed / rest |
| `I` | narrow open |
| `O` | round open |
| `E` | wide open |
| `N` | closed with slight press (m/n/b) |

### Mapping

```
phoneme → shape    (a→O, i→I, u→O, e→E, o→O, m/b/p→N, else→I)
```

Then quantise to 12 fps and add:

- 1-frame delay after onset (mouths lead or lag by a beat in real anime; pick one and be consistent),
- no mouth movement during pauses (this is the most common artefact),
- a 2-frame settle to `A` at the end of each phrase.

### Implementation

```
1. Forced alignment (Whisper word times + a G2P for JP/EN) → phoneme intervals
2. Quantise to 12 fps
3. Drive the mouth layer from the expression bank (no diffusion)
4. Optional: MuseTalk/ LatentSync only for a hero close-up, never for a full scene
```

**Do not** run a video lip-sync model over the whole shot: it will redraw the entire face every frame and destroy identity (`MuseTalk` is designed for real faces, not line art). Use it on a crop, for a 3-second hero shot, and composite back.

## 14.5 Music

| Tool | Licence | VRAM | Use |
|---|---|---|---|
| **ACE-Step 1.5** | MIT | <4 GB (2B turbo, INT8, LM off) | primary: cue generation from text + tempo |
| **Stable Audio Open** | Stability community licence | ~6 GB | textures, ambience, drones |
| **MusicGen (small/medium)** | CC-BY-NC (weights) | ~4 GB | research only |
| **FMA / CC music** | per-track CC | — | licensed library, real performances |

### Cue sheet format

```json
{
  "cue_id": "mus_0032",
  "scene": "sc_0007_003",
  "t_in": 0.0, "t_out": 29.9,
  "tempo": 68, "key": "A minor",
  "instrumentation": ["piano", "strings", "soft pad"],
  "mood": ["melancholic", "restrained", "hopeful at the end"],
  "dynamics": [
    {"t": 0.0, "level": 0.3},
    {"t": 12.0, "level": 0.45},
    {"t": 19.1, "level": 0.0},
    {"t": 27.5, "level": 0.5}
  ],
  "notes": "drop completely at the hold (b4); re-enter only after she leaves"
}
```

The `dynamics` curve is generated by the director from the emotion arc, and the music is generated in **sections** (8–16 s) rather than as one 30 s block, so entries and dropouts land exactly.

### The dropout rule

The single most effective emotional tool in the mix: **remove the music** at the moment of maximum feeling. Not a swell — a hole. Then let room tone carry it. Most AI films do the opposite.

## 14.6 Ambience and foley

| Layer | Source | Level |
|---|---|---|
| Room tone | recorded or generated (30 s loop per location) | −34 to −28 LUFS |
| Exterior bed | wind, distant traffic, birds | −30 |
| Foley | footsteps, cloth, door, chair, cup | −24 to −18 |
| Detail | clock, pen, page turn, breath | −28 to −20 |
| Silence | *nothing but room tone* | — |

Every location gets a **room tone asset** stored with the environment. Without it, cuts sound empty and dialogue sounds recorded in a vacuum.

Foley comes from the shot list: any visible action with a plausible sound gets one. Missing foley is the most common reason a scene feels "AI".

## 14.7 The mix

### Targets (web/film delivery)

| Item | Target |
|---|---|
| Integrated loudness | −16 LUFS (web), −23 LUFS (broadcast) |
| True peak | ≤ −1.0 dBTP |
| Dialogue | −18 to −16 LUFS short-term |
| Music under dialogue | −6 to −10 dB relative |
| Ambience | −30 to −26 |
| Silence floor | ≤ −60 dBFS (no digital black) |

### Chain

```
dialogue:  HPF 80 Hz → de-ess → EQ (200–400 Hz control) → compressor 2:1 → 
           [optional: slight room reverb matched to the scene]
music:     EQ carve 1–4 kHz (−2 dB) → sidechain duck under dialogue (−4 dB, 150 ms)
ambience:  loop, crossfade 1 s at cuts
master:    bus comp 1.5:1 → limiter −1 dBTP → LUFS normalise
```

### Ducking, not lowering

Lowering the music for the whole scene makes it feel far away. Ducking it only under dialogue keeps it present and lets it breathe in the gaps. That difference is most of what "professional mix" means.

## 14.8 Silence as a scheduled element

The director can schedule silence explicitly:

```json
{"kind": "silence", "t_in": 19.0, "t_out": 22.5, "keep": ["room_tone", "breath"]}
```

Rules:

- never total digital silence (it reads as a dropout, not a choice),
- at least 1.5 s,
- follow it with a quiet sound (cloth, breath, footstep) to re-enter the world,
- never put silence over a cut unless the cut is the point.

## 14.9 Per-shot audio checklist

- [ ] Dialogue generated with the emotional prosody from the spec
- [ ] Word timings extracted, shot duration adjusted to fit
- [ ] Lead-in ≥ 0.25 s, tail ≥ 0.4 s
- [ ] Lip shapes driven from the expression bank (no diffusion)
- [ ] Music cue has an entry and (usually) a dropout
- [ ] Room tone present under every shot in the scene
- [ ] Foley for every visible action
- [ ] Dialogue ducking applied
- [ ] Loudness normalised to target, true peak ≤ −1 dBTP
- [ ] Listened to on laptop speakers **and** headphones (both matter)

## 14.10 What kills the illusion

| Failure | Fix |
|---|---|
| TTS reads the line "flat" | emotion prosody table + longer pauses |
| Mouth moves during silence | gate mouth by VAD/word times |
| Music covers the performance | duck + dropout, not volume-down |
| Cuts are silent | room tone bed across the scene |
| Voices change between scenes | one voice asset per character, always |
| Every line is the same length | vary rate; add breath before long lines |
| No room | add a 0.3–0.8 s reverb matched to the location |
| Loudness jumps between shots | normalise per scene, not per shot |

## 14.11 Audio is the cheapest quality win in the project

A shot with mediocre visuals and excellent sound reads as a real film. A shot with beautiful visuals and flat sound reads as a demo. Given a fixed budget of time, **spend it on the mix before spending it on more resolution.**

---

## Development test workflow — state at 2026-12-26

**Working state.** **Not implemented.** `engine/` is video-only: there is no
TTS, voice conversion, prosody control, lip-sync, music/separation, mixing or
muxing code, and the rendered MP4s (`render.encode_frames` via FFmpeg libx264)
carry no audio stream. No audio model is among the six installed ONNX graphs
(depth, SD1.5 text/UNet/VAE, ISNet, SegFormer, Real-ESRGAN, RIFE). The
audio-first workflow, timing rules, lip shapes and silence-as-tool sections
remain a plan.

**What verifies this document.**

- Nothing — no test group exercises audio, and the render cases only decode
  video frames with OpenCV. A passing 176-case matrix is not evidence for any
  claim in this file.
- Adjacent decoded-video checks (`render`: MP4 frame counts, size, twos
  duplication) confirm only that video encoding is deterministic and
  frame-accurate, which any future audio mux step would rely on.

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
