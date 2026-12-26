# 01 — Vision and Scope

## 1.1 The product

**ANIME-MIND is an engine that produces emotionally legible anime scenes.** Not "anime-looking images". Not "a video that moves". Scenes where a viewer can read what a character feels, why, and how that feeling changes — without a caption explaining it.

The production target is a 30-minute film. The **engineering** target is a shot: a 10–20 second, multi-shot, emotionally-directed sequence with stable characters, coherent space, dialogue, and sound.

Between those two, everything is repetition, tooling and quality control.

## 1.2 Why "emotion-first" is also the smart engineering choice

Three reasons, in order of importance.

**a) It defines the unit of work.** "Make an anime film" is not a task. "Make a 12-second shot in which Character A moves from suppressed anger to grief, in three shots, with a slow push-in on the final beat" is a task with inputs, outputs and an acceptance test. Emotion gives us the acceptance test.

**b) It reduces the technical difficulty.** Fights and crowd sakuga require full-body articulation, effects animation, impact frames, speed lines, camera shake and 24 fps redraws. Emotional drama requires faces, hands at rest, small gestures, held frames, and camera restraint. On a 6 GB GPU, that difference is the difference between "possible" and "fantasy".

**c) It is the actual differentiator.** Open models already generate anime images well. Nobody has a system that reliably directs a performance. The scarce capability is not rendering — it is *knowing when a character should stay silent for two seconds*.

## 1.3 Scope, stated as a boundary

### In scope

| Dimension | Included |
|---|---|
| Genre | Drama, romance, slice-of-life, family, grief, coming-of-age, quiet fantasy |
| Emotion set | 12 primaries + blends, with intensity, suppression and transition |
| Characters | 1–3 per shot, 2–4 principal identities per film |
| Environments | Interiors, streets, classrooms, rooftops, fields, rain, snow, dusk, night |
| Camera | Locked, pan, tilt, slow push-in, pull-back, rack focus (as layer blur), 2.5D parallax |
| Format | 640×360 → 1280×720, 24 fps delivered from 12 fps keys |
| Duration | Shots 3–20 s; scenes 20–90 s; film 30 min at completion |
| Audio | Dialogue (TTS + optional human), music, ambience, silence |

### Out of scope (deliberate)

| Excluded | Why |
|---|---|
| Combat, martial arts, weapons, gore | 10× the articulation and effects cost; wrong optimisation target |
| Large crowds, armies, mecha | Every agent must be identity-locked; cost scales with count |
| Full 3D CG anime (like *Revisions* or *Land of the Lustrous*) | Different rendering paradigm; not our reconstruction target |
| Photoreal or "anime-real" hybrid | We model cel-shaded anime, not semi-realistic 3DCG |
| Real-time interactive | Offline rendering only; a laptop cannot do both |
| Voice cloning of real actors | Consent and legal risk; see `20_LEGAL_ETHICS.md` |
| Uncensored / adult content | Not the product; not a data source |

**Consequence of this boundary:** every dataset, annotation and evaluation in this project is filtered to non-combat, character-driven footage. That is a *feature*: it means the model sees thousands of examples of exactly the thing it must produce, instead of spreading capacity across every genre.

## 1.4 What "understanding" means here, operationally

"We want the AI to understand anime" is unfalsifiable. We replace it with five measurable behaviours. Each has a test in `16_EVALUATION.md`.

| Capability | Operational test |
|---|---|
| **Shot parsing** | Given an episode, output shot boundaries with F1 ≥ 0.90 against human cuts, and classify shot scale (ECU/CU/MS/FS/WS) with ≥ 0.85 accuracy |
| **Layer parsing** | Given a frame, output ≥ 3 depth-ordered layers separating character / midground / background, judged by a human on 50 frames |
| **Emotion reading** | Given a clip, predict the dominant emotion and its transition, matching human annotation on ≥ 70% of clips (chance ≈ 20%) |
| **Identity** | Same character across 20 shots: face-embedding cosine ≥ 0.75 and human "same character?" ≥ 90% |
| **Direction** | Given a beat sheet, produce a shot list whose ordering a human rates ≥ 4/5 for "would this cut work?" |

If those five hold, the system "understands" anime in the only sense that matters: it can act on it correctly.

## 1.5 The six intelligences (and what each is really for)

| System | Job | Implementation reality |
|---|---|---|
| **Emotion** | Represent and generate performance | Label schema + classifier critic + prompt compiler. Not a generative model at first. |
| **Character** | Keep one identity across shots | Layer decomposition + LoRA/adapter + face embedding gate |
| **World** | Keep space coherent | 2.5D layer stack + depth model + camera solve |
| **Cinematic** | Choose shot, scale, movement, cut point | Rule-based shot grammar + LLM planner, constrained by a shot DSL |
| **Animation** | Produce motion | 12 fps key drawings → 2.5D warp → RIFE → 24 fps; diffusion only where warp fails |
| **Director** | Coordinate everything, reject bad output | LLM planner + programmatic critic loop |

Note what is **not** in that list: a giant end-to-end model. That is intentional. On this hardware, a system of specialised parts with explicit interfaces is not a compromise — it is the only architecture that fits, and it happens to match how animation is actually produced.

## 1.6 The one technical bet

> **Reconstruct the shot's layered structure, then re-animate the layers.**

Formally: for a shot, estimate

```
S = { L_i (RGBA layers), d_i (depth per layer), K (camera path), P (performance curves), A (audio) }
```

such that rendering `R(S)` reproduces the original frames. Once `S` exists, a *new* shot is produced by editing `S` — new camera path, new expression keys, new timing — rather than by sampling pixels from scratch. This is inverse rendering with a deliberately coarse model.

Why it wins on 6 GB:

- A 12-second shot at 24 fps is 288 frames. Diffusing 288 frames at 640×360 is hours of GPU and will flicker.
- The same shot as 12 layers × 8 key drawings is **~30 image generations**, a few seconds each, plus cheap analytic compositing.
- Anime is *already* made this way. We are automating the production method, not fighting it.

Everything else in this documentation is downstream of this paragraph.

## 1.7 Non-goals for the first year

Written down so they can be refused politely later:

1. Replacing a studio. A 30-minute film is the target; matching a professional team is not.
2. A general-purpose anime model that beats AniSora or Wan on public benchmarks. We are not competing on raw generation; we compete on control and performance.
3. Real-time. Not on this GPU.
4. Multilingual lip-sync accuracy beyond Japanese/English phoneme sets.
5. Distribution or commercial release of anything trained on non-commercial research data. See `20_LEGAL_ETHICS.md`.

## 1.8 Success ladder

| Level | Deliverable | Pass condition |
|---|---|---|
| L0 | Pipeline | One episode ingested, parsed, annotated, queryable |
| L1 | Single shot | 8 s, 1 character, 1 emotion, stable identity, no flicker |
| L2 | Emotional beat | 12 s, 2 characters, emotion transition readable without captions |
| L3 | Scene | 60 s, 4–6 shots, camera grammar, dialogue, music |
| L4 | Sequence | 5 min, acts and pacing, continuity across environments |
| L5 | Film | 30 min, coherent emotional arc |

Each level has a gate in `17_ROADMAP.md`. **Nothing advances until the current gate passes with a human reviewer who did not build it.**

---

## Development test workflow — state at 2026-12-26

**Working state.** The narrow end of the scope runs end to end: a generated
keyframe becomes a 2.5D layered shot (plates, matte, per-pixel depth, camera,
fog/dust/grade), shots are cut into an edited scene and encoded at 1280×720 /
24 fps. Nothing in `engine/` targets combat or action content; the content
comes from prompts (four scene keys plus one random emotional-prompt case).
What is *not* built: the emotion model, the character actor, the director, and
anything that would reach levels L3–L5 of the success ladder. The levels that
are demonstrably reachable today with borrowed pre-trained ONNX models are a
moving single shot (L1) and a multi-shot scene with dips and cuts (L2).

**What verifies this document.**

- `real-pipeline` builds real shots from the generated keys and asserts they
  pass the QC gate; `qc` covers the gate itself; `render` covers encoding,
  twos, and scene mixing; `scene` covers cut/dissolve/dip timing.
- The measured artifacts are `E:\am\work\scene4\scene.mp4` (19.5 s, four
  shots, 468 unique frames, 1280×720) and the random-prompt 4 s shot in
  `E:\am\work\random\random.mp4`.
- Scope discipline is verified only negatively — there is no combat/action
  module in `engine/anime_mind` — not by any test of artistic value.
- Not covered: "emotion-first" as a creative claim, L3–L5 of the ladder.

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
