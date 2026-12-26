# 06 — Ingest Pipeline

The goal: turn a pile of video files into a queryable, reproducible, provenance-tagged corpus of shots, frames, layers, depth and audio — with no manual steps and full resumability.

Everything here runs on the target machine (FFmpeg 9.1, Python 3.11, 6 GB GPU).

## 6.1 Directory contract

```
data/
├── source/<source_id>/raw.mp4
├── source/<source_id>/meta.json
├── frames/<source_id>/<shot_id>/f_000123.jpg
├── keyframes/<source_id>/<shot_id>/k_00.jpg
├── layers/<shot_id>/l0_char.png l1_mid.png l2_bg.png depth16.png
├── audio/<source_id>/full.wav dialogue.wav music.wav sfx.wav
├── transcripts/<source_id>.json
├── generated/<film_id>/<shot_id>/
└── anime_mind.db
work/                     # scratch, deletable
```

Rule: **derived paths are deterministic** from `(source_id, shot_id, frame_index)`. If a path is not derivable, it cannot be rebuilt, and it will be lost.

## 6.2 Probe and register

```bash
ffprobe -v error -print_format json -show_format -show_streams \
  "data/source/src_0007/raw.mp4" > work/probe.json
```

Capture: duration, fps (r_frame_rate and avg_frame_rate — they differ on VFR sources), width, height, pix_fmt, colour range, audio channels/rate, subtitle streams, container.

**Anime-specific trap:** many releases are VFR or telecined. If `avg_frame_rate != r_frame_rate`, normalise to CFR before any frame math, or your timestamps will drift:

```bash
ffmpeg -i raw.mp4 -vsync cfr -r 24 -c:v libx264 -crf 18 -preset veryfast \
       -c:a aac -b:a 192k work/cfr.mp4
```

Also strip letterbox once, at ingest, and record the crop in `meta.json`. Every later coordinate depends on it.

## 6.3 Shot detection

Two passes, because anime has both hard cuts and flashes.

**Pass 1 — content-aware detection (fast).**

```bash
scenedetect -i work/cfr.mp4 -o work/scenes \
  detect-adaptive --threshold 2.5 --min-scene-len 24 \
  list-scenes --filename scenes.csv
```

**Pass 2 — verification.** For each candidate boundary, compute:
- mean absolute frame difference over a ±2 frame window,
- histogram intersection,
- whether the frame difference is a *flash* (returns to previous content within 3 frames).

Reject boundaries that are flashes or camera shake. Merge shots shorter than 1.2 s (24 frames at 24 fps) into their neighbour unless they are a deliberate insert (a 12-frame eye close-up is real and must be kept — check for a face taking > 25% of frame area).

TransNetV2 is a stronger learned detector if the heuristic profile fails on a particular show. Keep both: the heuristic for speed, TransNetV2 for a second opinion on a 30-second sample.

**Output:** `shots.csv` with `shot_id, start_frame, end_frame, start_s, end_s, duration_s, boundary_score`.

## 6.4 Frame sampling

Two different products come out of one decode.

### A. Analysis frames (1 fps, full shot coverage)

```bash
ffmpeg -i work/cfr.mp4 -vf "fps=1,scale=1280:-2" -q:v 2 \
  "data/frames/src_0007/%06d.jpg"
```

Use JPEG q2 (≈q90). Not PNG: 100 k frames of PNG will eat the disk and the dataloader.

### B. Key drawings (the frames that carry the drawing)

Anime holds drawings. Most frames are duplicates or near-duplicates. Keep a frame if:

```
phash_distance(frame, previous_kept) > 4   OR   mean_abs_diff > 2.0
```

This typically reduces 24 fps to **8–14 unique drawings per second**, which is exactly the "on twos/threes" structure we want (`23_GLOSSARY.md`).

```python
def is_key(prev, cur, prev_hash, phash_thresh=4, diff_thresh=2.0):
    return (phash_dist(prev_hash, phash(cur)) > phash_thresh
            or mean_abs_diff(prev, cur) > diff_thresh)
```

Store the result as `is_key` in the frame table and as `k_XX.jpg` files. Key drawings are what the depth model, the layer model and the identity model train on. Analysis frames are what the shot-level metrics use.

## 6.5 Quality filtering (automatic, before any human sees it)

| Check | Method | Reject if |
|---|---|---|
| Black / near-black | mean luma | < 8 for > 80% of the shot |
| Frozen shot | frame diff over the shot | < 0.3 mean, and no camera movement detected |
| Blur | variance of Laplacian at 640 wide | < 60 |
| Exposure | histogram clipping | > 25% pixels at 0 or 255 |
| Text overlay | OCR (PaddleOCR / manga-ocr) area | > 5% of frame |
| Subtitle burn-in | OCR in bottom 20% band | any confident text line |
| Combat/fight | CLIP/VideoMAE classifier or a small trained head | p > 0.5 |
| Crowd | character count from detector | > 3 |
| CG 3D | style classifier (cel vs CG) | p(CG) > 0.6 |
| Aspect/size | probe | < 720p or cropped < 60% |

Write every rejection with a reason code. The rejection distribution tells you what your dataset is *not*, which is as useful as what it is.

## 6.6 Audio

### Extract

```bash
ffmpeg -i work/cfr.mp4 -vn -ac 2 -ar 48000 -c:a pcm_s16le \
  "data/audio/src_0007/full.wav"
```

### Separate stems

Use Demucs (htdemucs, 4-stem: drums/bass/other/vocals) or a lighter 2-stem split. For anime, "vocals" ≈ dialogue + some singing; "other" ≈ most music and ambience. It is imperfect but good enough to get clean dialogue for TTS analysis and to estimate music entry/exit.

```bash
demucs -n htdemucs --two-stems=vocals -o work/stems full.wav
```

### Transcribe with word times

faster-whisper, `large-v3-turbo`, int8 on GPU, language auto with a Japanese/English prior:

```python
from faster_whisper import WhisperModel
m = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8_float16")
segments, info = m.transcribe("dialogue.wav", vad_filter=True,
                              word_timestamps=True, language=None)
```

Store `{start, end, text, words:[{w, s, e, p}], speaker}`. Speaker diarisation (pyannote) is optional and requires a HF token; for a pilot, assign speakers by shot character count and voice clustering.

**Anime audio trap:** music swells and sound effects confuse VAD. Run VAD on the demucsed dialogue stem, not the full mix.

### Prosody features (for the emotion model)

For each dialogue line compute: F0 mean/range/slope, energy mean/variance, speaking rate, pause ratio, jitter, spectral tilt, and a voice-quality embedding (e.g., WavLM/Wav2Vec2 features). These are the measurable part of "voice changes" in the emotion labels.

## 6.7 Shot-level classification

Cheap, useful labels that make the corpus queryable:

| Label | Method |
|---|---|
| Shot scale (ECU/CU/MS/FS/WS) | face-box height / frame height ratio + character box height |
| Angle (low/eye/high) | face landmarks + horizon estimate; manual override on 10% |
| Camera move (static/pan/tilt/zoom) | global homography over the shot; classify by the transform |
| Character count | detector + tracker |
| Place (interior/exterior, time of day) | VLM prompt on first keyframe, human-checked |
| Emotion (shot-level prior) | dialogue prosody + face cues + VLM caption; human confirms |

The VLM captions here are *not* the ground truth. They are index terms that let you query 8,000 shots in a second. Ground truth lives in the annotation layer (`07_ANNOTATION_SCHEMA.md`).

## 6.8 Idempotency and resumability

Every step is a pure function of its inputs and writes a `.done` marker with an input hash:

```
work/state/{step}__{source_id}__{input_sha8}.done
```

If the marker exists, skip. If the input changes, the hash changes and the step re-runs. This one pattern means that a crash at hour 9 of a 12-hour job costs you 20 minutes, not a day. On a laptop that thermally throttles and occasionally loses the GPU driver, this is not optional.

## 6.9 One-command pipeline

```
python -m data_engine.ingest --source data/source/src_0007 --profile pilot
```

Stages in order, each independently runnable:

```
probe → normalise → shot_detect → qc_filter → frames_1fps → keyframes
      → audio_extract → demucs → whisper → classify → manifest → commit
```

`commit` writes the SQLite rows and the Parquet manifest in one transaction. If `commit` does not run, nothing downstream can see the work.

## 6.10 Cost per hour of source (measured-class estimate)

| Stage | Time | Notes |
|---|---|---|
| Probe + normalise | 1–2 min | CRF 18 re-encode is the slow part |
| Shot detect | 0.1–0.2 min/min | decode-bound |
| 1 fps frames | 0.05 min/min | NVDEC |
| Keyframes (pHash + diff) | 0.15 min/min | needs full decode |
| Demucs | 1–3 min/min | GPU if available |
| Whisper | 0.1–0.2 min/min | int8, VAD |
| Classification | 0.2 min/min | batched on GPU |
| **Total** | **~2–4 min per minute of footage** | ~40 h footage ≈ 1.5–3 h |

Ingestion is not the bottleneck. Annotation is.

## 6.11 Failure modes seen in practice

| Symptom | Cause | Fix |
|---|---|---|
| Shots are 0.2 s everywhere | flash/flicker triggers the content detector | use adaptive detector + flash rejection |
| One "shot" is the whole episode | slow cross-fade, no cuts | lower threshold; add histogram similarity |
| Frame timestamps drift | VFR source | normalise to CFR first |
| Depth/layer outputs misaligned | letterbox kept in one step, cropped in another | crop once, at ingest, record coordinates |
| Whisper output is gibberish | BGM in the VAD input | VAD on the demucsed dialogue stem |
| Dataset has the same show in train and test | split by file, not by show | split by `show_id` (`05_DATA_STRATEGY.md` §5.7) |
| Disk fills at hour 6 | PNG frames | JPEG q2, and delete source after extraction |
| Crash loses everything | no markers | `.done` markers + SQLite transaction |

## 6.12 Minimum viable ingest (do this first)

Before building the whole thing, prove the loop on **one 24-minute episode**:

1. probe and normalise,
2. detect shots,
3. extract 1 fps frames + keyframes,
4. demucs + whisper,
5. write the manifest,
6. open the DB and query "all shots 2–8 s, one character, medium shot, interior".

If that query returns 40 good shots, the data engine works. Everything else is repetition at scale.

---

## Development test workflow — state at 2026-12-26

**Working state.** This pipeline is **not implemented** in `engine/`. There is
no video probe/register, shot detection, frame sampling, quality filter, audio
separation or Whisper transcription code. The only adjacent tooling that
exists is `engine/tools/keys.py` (deterministic keyframe generation with a
manifest), `engine/tools/sheet.py` (contact sheet from an encoded video via
FFmpeg) and `engine/tools/download.py` (model downloads). The working data path
runs in the opposite direction: generated keys → shots → scene, not anime
video → structured data.

**What verifies this document.**

- `cli`: `sheet.py --help`, `keys.py --help` and `demo_still.py --help` exit
  cleanly; `keys.py` skip-path writes the manifest without a model; the bad
  sheet case exits non-zero with a readable message.
- `render` decodes encoded MP4s back with OpenCV to check frame counts and
  size, which is the only video-reading assertion in the suite.
- No case tests shot detection, sampling, filtering, demucs, Whisper or the
  directory contract of §6.1, because none of that code exists. The section
  remains a plan until a data-engine phase is built and receives its own test
  group.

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
