# ANIME-MIND

**A local, emotion-first anime production engine.**

Documentation set v0.1 — written 2026-12-10 against the machine it has to run on.

---

## Status

| Item | State |
|---|---|
| Documentation | Complete (this folder) |
| Code | Working runtime in `engine/` — see `25_BUILD_LOG.md` |
| Data | Reference stills only |
| Models | 3 pre-trained ONNX models in use; none trained |
| Hardware | RTX 3050 Laptop, 6 GB VRAM, 20 threads, 316 GB free on E: |

This folder is the **specification**, not a claim of implementation. Every number in it is either measured on this machine, taken from a published source (see `24_BIBLIOGRAPHY.md`), or explicitly labelled as an estimate.

**`25_BUILD_LOG.md` is the exception**: it is a record of what was actually installed, run and measured, including the failures. Where it contradicts an earlier document, it is correct.

---

## The thesis in one paragraph

Anime is not "video with a filter on it". It is a **layered, deliberately under-animated medium**: drawings on twos or threes, 2–4 parallax layers, a locked or slowly moving camera, and acting carried by a small number of key drawings plus timing. That structure is what makes a full video-diffusion pipeline the wrong tool and a **2.5D layered keyframe pipeline** the right one. If you reconstruct a shot as layers + depth + camera + an emotion-labelled performance curve, you can generate 8–12 key drawings per shot with a small image model, warp them in 2.5D, interpolate to 24 fps, and composite fog and light analytically — on a 6 GB laptop GPU. That is the whole engineering bet of this project, and the rest of the documentation exists to make it concrete.

---

## What this is

- A pipeline that **decomposes** anime into a structured, queryable scene description: shots, layers, depth, characters, camera motion, performance curves, audio, dialogue.
- A **depth model trained here** (`09_DEPTH_MODEL.md`), specialised for anime line-art and cel shading, because no public depth model respects anime layer structure.
- A **2.5D world** (`10_WORLD_3D.md`): layered plates placed at estimated depths, with physically-derived fog, haze, dust, bloom and god-rays.
- A **character system** (`11_CHARACTER_SYSTEM.md`) that keeps one identity stable across angles, distances and shots.
- An **emotion director** (`08_EMOTION_MODEL.md`, `13_DIRECTOR.md`) that turns a scene description into performance: which emotion, how intense, how long, how it transitions, what the camera and sound do.
- A **production loop** that renders shots, judges them, rejects the bad ones, and re-renders — the thing that separates a generator from a production system.

## What this is not

- Not a text-to-video wrapper. Prompts are the last 5% of this project.
- Not an action/fight generator. **Scope is emotional drama only** — see `01_VISION.md`. This is a deliberate difficulty reduction, not a limitation we are apologising for.
- Not a claim that a 30-minute film will be produced on this laptop this year. See `02_FEASIBILITY.md` for what a 6 GB card actually allows, and `18_FIRST_OUTPUT.md` for what the first real output will look like.
- Not trained from random initialisation. We train specialised models (depth, emotion critic, identity adapters); we borrow the video foundation. `15_TRAINING.md` explains exactly which is which and why.

---

## Document map

| File | What it answers |
|---|---|
| `01_VISION.md` | What exactly are we building, and what is out of scope? |
| `02_FEASIBILITY.md` | What can this specific machine actually do? Numbers, not vibes. |
| `03_PROBLEMS.md` | Every hard problem in the plan, ranked, with mitigations. |
| `04_ARCHITECTURE.md` | The system: modules, data contracts, the inverse-rendering loop. |
| `05_DATA_STRATEGY.md` | Where data comes from, what is legal, how much we need. |
| `06_INGEST_PIPELINE.md` | ffmpeg, shot detection, frame sampling, audio separation, QC. |
| `07_ANNOTATION_SCHEMA.md` | The exact JSON of a shot, a character, an emotion event. |
| `08_EMOTION_MODEL.md` | The core science: emotion representation, performance grammar, training. |
| `09_DEPTH_MODEL.md` | Building our own anime depth model on 6 GB. Full recipe. |
| `10_WORLD_3D.md` | 2.5D reconstruction, parallax camera, fog/dust/light physics. |
| `11_CHARACTER_SYSTEM.md` | Identity lock, layer decomposition, rig, consistency engine. |
| `12_GENERATION.md` | The model ladder that fits in 6 GB, with settings. |
| `13_DIRECTOR.md` | Story → beats → shot list → performance → retake loop. |
| `14_AUDIO.md` | TTS, lip sync, music, mixing, and the use of silence. |
| `15_TRAINING.md` | What we train, with configs, memory math and wall-clock estimates. |
| `16_EVALUATION.md` | How we know it is good, including automatic critics. |
| `17_ROADMAP.md` | Phases, gates, and a realistic week-by-week plan. |
| `18_FIRST_OUTPUT.md` | The v0.1 target and the exact artifacts you should expect. |
| `19_RISKS.md` | Risk register, kill criteria, and what to do when it fails. |
| `20_LEGAL_ETHICS.md` | Licensing, consent, voice cloning, disclosure, industry impact. |
| `21_TOOLING.md` | Windows setup, model download list, disk budget. |
| `22_BUDGET.md` | Cost of upgrades, cloud rental, unit economics per minute of film. |
| `23_GLOSSARY.md` | Sakuga, genga, ma, on twos, 2.5D, and the rest. |
| `24_BIBLIOGRAPHY.md` | Every paper, dataset and tool referenced, with links. |
| `25_BUILD_LOG.md` | What was really built and measured: versions, timings, bugs, revised plan. |

---

## Suggested reading orders

**If you are the person building this:** `25` → `02` → `03` → `04` → `09` → `12` → `15` → `17`.

**If you want to know whether the plan is sane:** `02` → `03` → `18` → `19` → `22`.

**If you care about the art:** `01` → `08` → `13` → `23`.

---

## The ten rules this project runs on

1. **Emotion is the product.** Visual quality that does not carry feeling is a failure, not a milestone.
2. **Structure beats scale.** On 6 GB, a correct 2.5D decomposition outperforms a bigger diffusion model every time.
3. **Every asset carries provenance.** `source_id`, licence, timestamp, annotator, model version. No exceptions.
4. **Data you own beats data you scrape.** Synthesise what you cannot license; licence what you cannot synthesise.
5. **Train what is small and decisive.** Depth, identity, emotion critique. Rent or borrow the giant video backbone.
6. **Anime is on twos.** Generate keys, not frames. Interpolate and warp; do not diffuse 24 times a second.
7. **Atmosphere is mathematics.** Fog, haze, dust and light are compositing equations over depth, not prompt tokens.
8. **The director must be able to say no.** A generation loop with no rejection criterion is not a production system.
9. **Judge with numbers, ship with eyes.** Automated metrics catch regressions; humans decide whether it is art.
10. **Say what is not working.** A doc that hides its failure modes is worse than no doc.

---

## Machine this was written for

```
GPU     NVIDIA GeForce RTX 3050 Laptop, 6144 MiB, driver 621.47, CUDA UMD 13.5
CPU     20 logical threads
Disk    C: 64 GB free / E: 319 GB free
Python  3.11.9
FFmpeg  9.1 (NVENC, whisper filter compiled in)
OS      Windows (WDDM)
```

Every VRAM figure, batch size and wall-clock estimate in this documentation is calibrated to **6 GB usable**, not to a 24 GB workstation. Where a design would need more, it says so and gives the upgrade path.
