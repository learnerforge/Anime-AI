# ANIME-MIND

**A local, emotion-first anime production engine.**

Documentation set v0.1 — written 2026-12-10 against the machine it has to run on.

---

## Status

| Item | State |
|---|---|
| Documentation | Complete (this folder); every document ends with its verification map against the running code |
| Code | Working runtime in `engine/` — keyframe → upscale → depth → matte → semantic plates → 2.5D parallax/fog → edited scene → MP4 |
| Data | 4 deterministically generated keys (`engine/examples/keys_example.json`) + 1 random-prompt case, in `E:\am\work`; no training corpus ingested yet |
| Models | 6 pre-trained ONNX model families on disk (5 in the active pipeline, RIFE unused); none fine-tuned; a small learned quality critic (NumPy ridge + logistic regression) is trained locally on synthetic degradations |
| Tests | **309 named cases, all passing** (`engine/tools/testcases.py`: 276 synthetic incl. 127 learned-critic cases + 33 real-model) plus the 60-check `engine/tools/selftest.py` gate |
| Hardware | RTX 3050 Laptop, 6 GB VRAM, 20 threads, 316 GB free on E: |

This folder is the **specification**, not a claim of implementation. Every number in it is either measured on this machine, taken from a published source (see `24_BIBLIOGRAPHY.md`), or explicitly labelled as an estimate.

**`25_BUILD_LOG.md` is the exception**: it is a record of what was actually installed, run and measured, including the failures. Where it contradicts an earlier document, it is correct. §16 of the build log records the development test matrix, and the closing section of each document states what is implemented today, which test group verifies it, and what remains a plan.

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

Outside this specification folder: [`../engine/README.md`](../engine/README.md)
documents the working runtime (`run_all.py` is the single end-to-end
command), [`../DATA.md`](../DATA.md) is the full data inventory (every model,
hash, prompt, seed and measured QC/render value), and
[`../bench/README.md`](../bench/README.md) documents the 309-script bench.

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

---

## Development test workflow

The working code in `engine/` is checked by one named-case matrix,
`engine/tools/testcases.py`, against the installed stack in `E:\am` (Python
3.11.9 venv, ONNX Runtime 1.24.4 DirectML, no PyTorch, 6 ONNX model families in
`E:\am\models`, 4 generated keys in `E:\am\work\gen`). Measured 2027-01-01 (after the learned critic was added):

| Command | Scope | Result |
|---|---|---|
| `E:\am\.venv\Scripts\python.exe engine\tools\testcases.py` | 276 synthetic cases, no model files, no GPU needed | 276 passed in ~38 s |
| `... testcases.py --real --json E:\am\work\tests\report_ml3.json` | adds 33 real-model integration cases | **309 passed, 0 skipped, 0 failed** |
| `... testcases.py --group <substring>` / `--real-only` / `--list` / `--verbose` / `--keep` | one group, only real cases, list names, tracebacks, keep scratch files | — |
| `E:\am\.venv\Scripts\python.exe engine\tools\selftest.py` | legacy regression gate (also one case in `cli`) | 60 checks, all pass |

Groups and counts — synthetic: `image_ops` 9, `camera` 11, `parallax` 20,
`atmosphere` 20, `layers` 10, `tokenizer` 1, `ddim` 3, `semantic` 17,
`plates` 14, `identity` 5, `qc` 8, `scene` 14, `render` 10, `cli` 7, `ml` 127.
Real: `real-assets` 7, `real-models` 10, `real-pipeline` 10, `ml` 6. Synthetic cases raise
nothing from the disk outside `E:\am`; real cases skip (not fail) when a model
or key is missing, so the synthetic suite is the commit gate and `--real` is
the release gate on this machine.

### What each document is verified by

| Document | Implemented today | Primary test groups |
|---|---|---|
| `01_VISION.md` | scope enforced by what exists: 2.5D emotion-first pipeline, no action/combat code; engine plays a 19.5 s generated-key scene | `real-pipeline`, `scene`, `qc` |
| `02_FEASIBILITY.md` | measured timings on this machine (key 43–62 s, build 2.3–3.0 s, render 0.181 s/frame at 720p); RAM still unmeasured | `real-models`, `render`, `cli` |
| `03_PROBLEMS.md` | mitigations that have code and measurements: P1 architecture, P5 identity template, P6 flicker, disocclusion/QC, matte leak | `qc`, `plates`, `real-pipeline`, `identity` |
| `04_ARCHITECTURE.md` | modules exist for keyframe, upscale, depth, matte, semantic plates, parallax, atmosphere, scene, render, QC; data engine/trainer do not | all groups |
| `05_DATA_STRATEGY.md` | provenance manifest for generated keys only (`keys.json`: prompts, seeds, settings, providers); no corpus ingested | `real-assets`, `cli` |
| `06_INGEST_PIPELINE.md` | not implemented in `engine/`; only key generation/manifest and contact-sheet tooling exist | `cli` (tooling only) |
| `07_ANNOTATION_SCHEMA.md` | no JSON schema code yet; only implemented structured contract is the scene edit list | `scene`, `real-assets` |
| `08_EMOTION_MODEL.md` | emotion model not implemented; only a learned *quality* critic (NumPy ridge + logistic regression) exists, not emotion labels | `ml` |
| `09_DEPTH_MODEL.md` | borrowed Depth Anything V2 Small runs on ONNX/DirectML; custom TOON-DEPTH not trained | `real-models` depth, `plates`, `real-pipeline` |
| `10_WORLD_3D.md` | 2.5D plates, parallax camera, per-pixel fog, dust, bloom, grade, disocclusion measurement | `camera`, `parallax`, `atmosphere`, `render`, `qc` |
| `11_CHARACTER_SYSTEM.md` | ISNet matte → one rigid subject plate; `{character}` prompt/seed template; no LoRA, expression bank or 3D proxy | `real-pipeline` matte/shot, `identity`, `plates` |
| `12_GENERATION.md` | SD1.5 int8 ONNX sampler with custom CLIP BPE and DDIM; 43–62 s per 768×448 key; no video diffusion | `real-models`, `tokenizer`, `ddim`, `real-assets` |
| `13_DIRECTOR.md` | no beat-sheet planner or retake critic; implemented directorial primitives are the edit list (cut/dissolve/dip) and timeline mix | `scene`, `render` |
| `14_AUDIO.md` | not implemented; rendered MP4s are silent | — (plan only) |
| `15_TRAINING.md` | no training possible on this machine (Smart App Control, no admin); only borrowed ONNX models run | `real-assets`, `real-models` |
| `16_EVALUATION.md` | automatic gate implemented: identity, flicker, exposed-fill thresholds plus 309-case matrix and a learned quality critic; human rubric not implemented | `qc`, `scene --qc`, `real-pipeline`, `ml` |
| `17_ROADMAP.md` | P0 environment done; P3/P5 partial (semantic plates, 19.5 s 4-shot scene); P1/P2/P4/P6–P8 pending | all |
| `18_FIRST_OUTPUT.md` | today's artifact is the 19.5 s four-key scene at 1280×720/24 fps + one random-prompt 4 s shot, not yet the scripted 28 s v0.1 | `real-assets`, `real-pipeline`, `render`, `cli` |
| `19_RISKS.md` | several technical risks now measured (tile seams, matte leak, un-premultiply, rest identity, exposed fill); RAM, licences, identity, training still open | `real-pipeline`, `qc`, `plates` |
| `20_LEGAL_ETHICS.md` | licence notes per installed model; no training data; tests check presence, not licence compliance | `real-assets` |
| `21_TOOLING.md` | exact env and pins: Python 3.11.9, numpy 2.4.6, opencv-headless 5.1.0.95, onnxruntime-directml 1.24.4, onnx 1.23.2, pillow 13.0.0 | `cli`, `real-assets` |
| `22_BUDGET.md` | $0 spent; 6 model families ~1.6 GB on E:; 276 synthetic cases in ~38 s, 309 with real | all |
| `23_GLOSSARY.md` | terms for the implemented pipeline (nearness, plate order, backplate, matte, QC metrics, test matrix) | — |
| `24_BIBLIOGRAPHY.md` | model cards/sources for the 6 installed ONNX model families; SegFormer licence still to confirm | `real-assets`, `real-models` |
| `25_BUILD_LOG.md` | §16: development test matrix, measured results, bugs found and fixed; §17: standing bench moved to `bench/`, recovery and re-runs; §19: learned quality critic (ML); §20: 20 extra ML cases and 289-case matrix; §21: 40 ML cases and 309-case matrix | all |
| `bench/README.md` | standalone 309-script bench in the repo: per-script runner, round runner, stored historical round results (rounds 1, 3–12) | `bench/run_round.py` |

For repeated execution there is a standing bench in the repo:
`bench/` holds one standalone script per case (`bench/scripts/`, 309 files)
and `bench/run_round.py`, which runs a full 309-script round (276 synthetic
pooled, 33 real sequential) and stores per-script JSON, round summary and log
under `bench/runs/round_NNNN/` plus `bench/history.jsonl` and
`bench/latest_summary.json`. Interrupted rounds (no `summary.json`) are
moved to `bench/runs/_incomplete/` on the next start and never counted;
scratch directories are auto-cleaned; runtime output is git-ignored. Nine
complete rounds from the first continuous schedule were stored before the
move from `E:\am\train-test-150`, and two more were run after the move (11
complete historical rounds on the 176-script matrix). After the ML critic
expanded the matrix to 269 scripts, round 0013 ran the full 269 and passed
269/269 in 386.5 s; 20 more ML cases took it to 289 scripts (round 0014:
289/289), and another 20 took it to 309 scripts (see `bench/README.md` and
`25_BUILD_LOG.md` §17, §19, §20, §21).

Workflow rule for future changes: run the synthetic suite before every
commit (it is the fast gate) and `--real` before claiming a pipeline change
works on this machine; when a case fails, fix the engine or the expectation,
then update the relevant document's closing section if behaviour changed.
