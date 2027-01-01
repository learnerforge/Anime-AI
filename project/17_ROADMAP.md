# 17 — Roadmap

Two tracks run in parallel: **the pipeline** (engineering) and **the corpus** (data/annotation). They meet at the first shot.

Assumed availability: 3–5 focused hours per day, 5 days a week. If you have 1–2 h/day, multiply all durations by 2.5 and cut Phase 7.

## 17.1 Phase overview

| Phase | Weeks | Goal | Gate |
|---|---|---|---|
| **P0** Environment | 1 | Tools installed, one video probed and decoded | one command ingests one file |
| **P1** Data engine | 2–4 | 40 h ingested, shot/frames/audio/manifest | query returns 100 usable shots |
| **P2** Corpus + emotion validation | 4–7 | 150–300 clips labelled; cue→emotion sanity check | cue vectors predict emotion ≥ 60% |
| **P3** Synthetic renderer + depth | 6–10 | 5k synthetic frames; depth v1 trained | ordinal accuracy ≥ 0.85, A/B ≥ 60% |
| **P4** Character system | 8–11 | 1 character fully assetised, gate passing | identity grid 18/20 |
| **P5** First shot | 10–13 | 8–12 s, 1–2 shots, sound | rubric ≥ 3.5, boil test passes |
| **P6** Scene | 13–20 | 40–60 s, 4–6 shots, emotion arc | rubric ≥ 4, cut/silence tests pass |
| **P7** Sequence | 20–32 | 3–5 min, continuity, music | watchable without excuses |
| **P8** Film | 32–80 | 30 min | the actual goal |

Dates are not promised. Gates are.

## 17.2 P0 — Environment (1 week)

- [ ] Python 3.11 venv, torch CUDA 12.x, ffmpeg path verified
- [ ] CUDA sysmem fallback disabled (NVIDIA panel)
- [ ] 300 GB free on E:, short paths (`E:\am\`), OneDrive off
- [ ] `ffprobe`, `ffmpeg`, `scenedetect`, `faster-whisper` working
- [ ] SD1.5 anime checkpoint generating a 512² image in < 10 s
- [ ] One episode probed, normalised to CFR, shots detected

**Gate:** a single script ingests one file end-to-end and writes a manifest row.

**Failure branch:** if the environment takes more than a week, you are fighting Windows. Switch to WSL2 with CUDA passthrough or accept a slower, more manual setup — but do not start modelling on a broken base.

## 17.3 P1 — Data engine (weeks 2–4)

- [ ] `probe → normalise → shots → qc → frames → keyframes → audio → whisper → classify`
- [ ] `.done` markers, SQLite, Parquet manifest
- [ ] provenance fields on every row
- [ ] 40 h ingested, 6k–10k shots
- [ ] rejection log working

**Gate:** the query "shots 2–8 s, 1 character, medium, interior, no text" returns ≥ 100 results with ≥ 90% precision on a 30-shot spot check.

**Failure branch:** if shot detection is poor on your sources, spend two days on TransNetV2 + manual boundary correction on 200 shots. Do not build the rest on bad cuts.

## 17.4 P2 — Corpus and emotion validation (weeks 4–7)

- [ ] cue vocabulary frozen (v1)
- [ ] labeler tool (even if it is a notebook with a video player)
- [ ] 40 clips labelled for the sanity check
- [ ] cue→emotion logistic regression
- [ ] decision: continue, or revise the vocabulary
- [ ] 150 clips labelled (minimum), 300 target
- [ ] κ measured on 10% double-annotated

**Gate:** cue vectors predict the intended emotion at ≥ 60% on held-out clips.

**Failure branch:** if accuracy is 30–40%, the cues are wrong or the labels are noise. Do not train a critic on it. Re-derive the cue set from 10 clips with 3 annotators and try again. If it is still low after two attempts, reduce to 6 coarse emotions and accept a coarser product.

## 17.5 P3 — Synthetic renderer + depth (weeks 6–10)

- [ ] 2.5D scene builder (layers, depths, camera, expressions)
- [ ] toon shader, 3 lighting presets, 2 weather presets
- [ ] 5k synthetic frames with exact depth + masks
- [ ] teacher depth on 10k real keyframes, filtered
- [ ] ordinal labels on 2k real frames
- [ ] depth v1 trained, evaluated, ONNX exported
- [ ] human A/B vs teacher

**Gate:** ordinal accuracy ≥ 0.85 and A/B ≥ 60%, or the model beats the teacher on ≥ 3 of 5 failure categories.

**Failure branch:** use the teacher + ordinal head; continue. The project does not depend on this model, only on having *a* depth signal.

## 17.6 P4 — Character system (weeks 8–11)

- [ ] character 1: brief, sheet, cleanup, expression bank
- [ ] LoRA trained, gate calibrated
- [ ] layer decomposition + rig
- [ ] proxy built (Hunyuan3D/TripoSR)
- [ ] voice reference generated
- [ ] identity grid test

**Gate:** identity grid ≥ 18/20 including 2 profile shots.

**Failure branch:** if profiles fail, restrict the shot grammar to front/3-4 and use the proxy for turns. A film that never shows a profile is a stylistic choice, not a bug.

## 17.7 P5 — First shot (weeks 10–13)

The single most important milestone. Everything before it is preparation; everything after is scale.

- [ ] one 8–12 s shot, 640×360 → 720p, 24 fps
- [ ] one character, one emotion transition, dialogue
- [ ] depth, layers, warp, interpolation, atmosphere
- [ ] TTS + lip shapes + room tone + one music cue
- [ ] automatic metrics + human rubric

**Gate:** rubric ≥ 3.5, identity ≥ 0.75, boil test passes, readability 4/5.

**Failure branch:** if it fails on identity, fix P4. If it fails on boil, fix the pipeline (keys + warp). If it fails on feeling, fix the performance curves and add a hold. Do not add shots until one shot works.

## 17.8 P6 — Scene (weeks 13–20)

- [ ] 40–60 s, 4–6 shots, two characters
- [ ] continuity checker
- [ ] critic loop with 3 retakes
- [ ] music cue with a dropout, room tone, foley
- [ ] cut test and silence test

**Gate:** rubric ≥ 4 average, no shot < 3, cut test passes, silence test passes.

**Failure branch:** if shots are individually good but the scene is boring, the problem is coverage and pacing, not rendering. Fix the beat sheet.

## 17.9 P7 — Sequence (weeks 20–32)

- [ ] 3–5 min, 20–40 shots, 2 environments, 3 characters
- [ ] acts and pacing (`13_DIRECTOR.md` §13.8)
- [ ] continuity across scenes (wardrobe, time, props)
- [ ] full mix to −16 LUFS
- [ ] titles, credits

**Gate:** a person who did not build it watches it once, without notes, and can describe the emotional arc.

**Failure branch:** if the arc is unclear, the problem is writing. No model fixes a weak script.

## 17.10 P8 — Film (weeks 32–80)

- [ ] 25–35 min, 150–250 shots
- [ ] 3 acts, 8–12 sequences
- [ ] consistent cast, locations, score
- [ ] production pipeline stable enough to run daily

**Gate:** watchable end to end. Not "good for AI" — watchable.

**Reality:** at 5–15 finished seconds per working day, a 30-minute film is 4–10 months of production *after* the pipeline is mature. That is the honest number.

## 17.11 The 6-week sprint (if you want a proof of concept fast)

This is the compressed version, and it deliberately skips the film.

| Week | Deliverable | Gate |
|---|---|---|
| 1 | ingest pipeline + 5 h footage + manifest | 200 usable shots queryable |
| 2 | 40 clips labelled + cue sanity check | cue→emotion ≥ 60% |
| 3 | synthetic renderer + 2k frames + depth training run | depth overfits, then trains |
| 4 | depth v1 + character 1 sheet + LoRA | identity gate passes on front/3-4 |
| 5 | shot 1 rendered (no audio) | boil test passes |
| 6 | shot 1 with audio + rubric | rubric ≥ 3.5 |

At the end you can answer three questions with evidence:

1. Can this pipeline extract structure from anime? (yes/no, with numbers)
2. Can it hold one identity across a shot? (yes/no, with the grid)
3. Does the result feel like direction rather than generation? (rubric)

If two of three are yes, continue. If none, re-scope to the analysis tool (which is still valuable).

## 17.12 Parallel work that does not need the GPU

Useful during training runs and renders:

- write the shot grammar and 6 hand-authored shot lists,
- build the labeler UI,
- write the cue vocabulary and the prosody table,
- collect and licence sources,
- prepare the character briefs and sheets (human art review),
- write the evaluation sheets and recruit raters,
- document the pipeline as you build it.

On a single machine, half the project is not GPU-bound, and pretending otherwise wastes months.

## 17.13 Decision log

Keep `docs/DECISIONS.md` with one entry per significant choice:

```
2026-12-18  Chose 2.5D layered rendering over video diffusion.
            Reason: 20 min/shot vs 40 min/5s, and no boil.
            Reversal cost: high. Confidence: high.
```

Six months from now you will not remember why, and you will be tempted to re-litigate. The log ends the argument.

## 17.14 What "on track" looks like

- Week 4: shots in a database, not folders.
- Week 7: a number for emotion readability, however bad.
- Week 10: a depth model that beats the teacher on ordering.
- Week 13: one shot you would show someone.
- Week 20: a scene you would show a stranger.
- Week 32: five minutes that holds attention.

If any of those is missing, the schedule is lying and you should trust the artefact, not the plan.

---

## Development test workflow — state at 2026-12-26

**Working state against the phase plan.**

| Phase | State today | Evidence |
|---|---|---|
| **P0 Environment** | **Done.** `E:\am` layout, Python 3.11.9 venv, pinned requirements, six ONNX model families (1.60 GB), DirectML provider, selftest, 176-case matrix | `real-assets` 7 cases; `cli` |
| **P1 Data engine** | **Not started.** No ingest code exists | none |
| **P2 Corpus / emotion validation** | **Not started.** No corpus, no annotations | none |
| **P3 Synthetic renderer + TOON-DEPTH** | **Partial.** 2.5D renderer, camera, atmosphere, semantic plates work with borrowed Depth Anything V2 Small; the custom TOON-DEPTH is not trained | `camera`, `parallax`, `atmosphere`, `semantic`, `plates`, `real-models` depth |
| **P4 Character system** | **Partial.** ISNet matte → one rigid subject plate, un-premultiply, row-fill backplate; `{character}` prompt/seed template. No LoRA, expression bank, rig or cross-shot identity gate | `real-pipeline` matte/shot, `identity`, `plates` |
| **P5 First shot** | **Partial.** Four generated keys → 19.5 s four-shot scene, 468 unique frames at 1280×720 / 24 fps in 84.8 s, QC PASS on all four shots; one random-prompt 4 s shot also QC PASS. Not the scripted performance of `18_FIRST_OUTPUT.md` | `real-pipeline`, `real-assets`, `render`, `scene`, `qc` |
| **P6 Sound** | **Not started.** Rendered MP4s are silent | none |
| **P7 Director / emotion engine** | **Not started.** Only the edit list (cut/dissolve/dip) exists | `scene` (primitives only) |
| **P8 Film** | **Not started** | none |

The gate discipline of this roadmap is mirrored by the test matrix: each
implemented phase has a command that must pass before work continues — the
synthetic suite before a commit, `--real` before a pipeline change is claimed
on this machine, and `scene.py --qc` before a shot is accepted. Phases that
have no code have no tests; the "Working state" paragraphs in the individual
documents state that explicitly.

**What verifies this document.**

- `real-assets`: models, keys, manifests, examples, random case, tokenizer.
- `real-models`: every borrowed model's forward behaviour.
- `real-pipeline`: real shot builds and QC on four stacks.
- `cli`: the entry points and `--list` totals.
- Not covered: P1/P2/P6/P7/P8, because they do not exist yet.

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
