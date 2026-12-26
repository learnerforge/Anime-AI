# 03 — The Problems

Every project fails for a reason that was visible in advance. This is the list, ranked by what will actually hurt. Each entry states the problem, why it bites *here* (6 GB, one person, anime), and the mitigation. Severity is about project death, not annoyance.

Legend: **S1** = can end the project. **S2** = can stall it for months. **S3** = will cost time but is solvable.

---

## P1 — The compute ceiling is not a hardware problem, it is an architecture trap

**S1.**

The instinct is "train a video model". On 6 GB that is impossible, so the plan quietly becomes "use a big open model", and then every 5 seconds of output costs 20 minutes, which makes iteration impossible, which makes the director loop impossible, which kills the project. The trap is not VRAM; it is **iteration latency**.

**Mitigation:** the layered keyframe architecture (`01_VISION.md` §1.6). Generation must be minutes-per-shot, not hours-per-shot, or you cannot debug it. Enforce a rule: *any component that takes more than 10 minutes to produce one shot is a batch job, never part of the interactive loop.*

---

## P2 — Licensing of training data

**S1.**

Almost every high-quality anime dataset is either (a) scraped from copyrighted broadcasts, (b) licensed CC-BY-NC for academic use only, or (c) both. Sakuga-42M is CC BY-NC-SA 4.0 and academic-only. AnimeShooter is built from YouTube segments. Danbooru images are copyrighted by their artists. A model trained on them can be a research artifact; a *product* built on them is a legal problem.

**Mitigation:** three-tier data strategy (`05_DATA_STRATEGY.md`):

- **Tier A (commercial-clean):** synthetic data you generate yourself with permissively-licensed generators, commissioned art, public-domain and CC0 material, and your own animation.
- **Tier B (research-only):** NC datasets used for analysis, benchmarking and non-shipped research models. Never used for a released model.
- **Tier C (style/reference):** small, human-curated reference sets used at inference (adapters, IP-style references), not baked into weights.

Track tier on every asset. If you cannot state an asset's tier in one word, you cannot use it.

---

## P3 — There is no large, emotion-labelled anime performance corpus

**S1.**

There are face-expression datasets (thousands of anime faces tagged angry/happy/sad). There are emotion video datasets for live action and cartoons (EmoVid). There is **no** dataset of *anime performances* annotated with emotion + intensity + suppression + transition + body + voice + camera. That is precisely the thing the product needs.

**Mitigation:** build it. It is small enough to build by hand: 300–600 clips × 4–12 s covers the space. At 4 minutes of human annotation per clip, 500 clips is ~33 hours. This is the single highest-leverage manual work in the project, and it is a *research contribution* in itself. Full protocol in `08_EMOTION_MODEL.md`.

---

## P4 — Emotion annotation is subjective and will be inconsistent

**S2.**

Two people watching the same shot will disagree about whether a character is "sad" or "resigned", and both are right. If the label set is naive (six basic emotions), the model learns mush.

**Mitigation:** five-dimensional representation (emotion, intensity, suppression, duration, transition) plus *observable cues* (brow, gaze, mouth, breath, hands, posture, camera, sound). Annotators label **cues first, interpretation second**. Measure agreement per dimension; keep only dimensions with κ ≥ 0.5. Discard what cannot be agreed on — that is data hygiene, not failure. Blends are labelled explicitly (`anger+grief`), never averaged into a single word.

---

## P5 — Character identity drift

**S1.**

The moment the camera turns, the face changes. Across shots, hair colour shifts, the fringe flips, the eye shape mutates. This is the #1 reason AI anime "films" look like a slideshow of unrelated characters.

**Mitigation:** identity is an *asset*, not a prompt. Layer-decomposed character sheet + one LoRA/adapter per principal + a face-embedding gate that rejects any keyframe below cosine 0.75 against the reference + profile/side reference views generated *before* production starts. Never rely on text alone for identity. See `11_CHARACTER_SYSTEM.md`.

---

## P6 — Temporal consistency and "line boil"

**S1.**

Diffusion models redraw the world every frame. Lines shimmer, flat colour fields crawl, eye highlights jitter, the background slowly melts. Viewers read this instantly as "AI slop" — it is more damaging than low resolution.

**Mitigation:** structural, not cosmetic:

- Generate **keys only** (8–12 per shot), never every frame.
- Warp keys with depth-based 2.5D rather than re-diffusing.
- Composite character layers over background layers so the background physically cannot change between frames.
- Interpolate with RIFE/FILM, which preserves line work far better than diffusion.
- Apply a temporal edge-stability check (`16_EVALUATION.md`) and reject shots that fail.

---

## P7 — Hands, teeth, ears, and profile faces

**S2.**

Hands are hard. Anime hands are also highly stylised (four fingers, simplified shapes), so general fixes do not apply. Profile and 3/4 faces are where identity models collapse.

**Mitigation:** direct around it. Emotional drama does not need detailed hands; use held poses, hands in pockets, hands at rest, over-the-shoulder framing, objects as occluders. Bake this into the shot grammar as *allowed shot types*. For faces, generate a per-character three-view reference set (front/3-4/profile) with the character LoRA, and prefer 3/4 over full profile until the identity gate passes on profiles.

---

## P8 — Anime motion is not natural motion

**S2.**

Anime is animated "on twos" (12 drawings/sec) or "on threes" (8/sec), with held frames, smear frames and deliberate timing. Video models trained on natural video produce smooth 24 fps motion that reads as *wrong* — too fluid, too "AI video". Conversely, too little motion reads as a slideshow.

**Mitigation:** treat timing as a first-class parameter. Represent each performance as a curve with explicit holds and beats (`08_EMOTION_MODEL.md` §5). Render at 12 fps keys, hold on twos by default, allow threes for stillness. Never let interpolation invent motion that was not keyed; RIFE is for converting 12→24, not for inventing acting.

---

## P9 — Depth from cel-shaded art is ambiguous

**S1.** (This one is the reason for `09_DEPTH_MODEL.md`.)

Public monocular depth models are trained on photographs. They fail on anime in specific, predictable ways: flat colour regions produce flat or noisy depth, line art produces edge artifacts, backgrounds painted with atmospheric perspective are read as blur rather than distance, and characters are often flattened into the background plate. Anime also *cheats* geometry: forced perspective, inconsistent scale, backgrounds that do not match the character's vanishing point.

**Mitigation:** train a dedicated model, supervised by something that knows the answer. We can manufacture ground truth two ways:

1. **Layer decomposition** (See-through, Apache-2.0) gives us per-part layers with inferred draw order → a depth *ordering* signal.
2. **Synthetic 2.5D renders**: take decomposed layers, place them at known depths in Blender, move a camera, render with a real Z-buffer. Now we have exact per-pixel depth for anime-styled images, for free, at unlimited scale.

Train a small temporal depth model (≈16 M trainable params on a frozen DINOv2-S trunk) on those pairs. This is the one place where "train your own model" is both necessary and possible on this hardware.

---

## P10 — Camera estimation on a 2D-layered image is underdetermined

**S2.**

A pan can be a camera move or a moving background. Parallax tells you relative depth, but with 2–4 layers and unknown focal length the solution is ambiguous. SfM/3DGS pipelines assume diffuse 3D scenes; anime is cardboard cutouts.

**Mitigation:** do not solve full 3D. Solve **layer-wise 2D transforms**: per-layer homography/affine + a global scale term, constrained by the estimated layer depth. For the *generative* side, the camera path is an explicit authored input (`K` in the scene state), not something to be inferred. Inference is only needed for reconstruction of reference footage. This converts an ill-posed problem into a constrained one.

---

## P11 — Layer separation hallucinates occluded regions

**S2.**

Decomposing a frame into layers requires inventing what is behind the character. Where that invention is wrong, parallax reveals garbage.

**Mitigation:** limit camera motion so disocclusion stays under ~10% of frame area; render only small parallax (typical anime pans are small); fill disocclusions with a cheap inpainting pass and then blur/desaturate them (they are almost always background texture, not detail). Reject any shot whose camera path exposes more than the pipeline can fill (`10_WORLD_3D.md` §6).

---

## P12 — Lip sync without phoneme-level timing

**S2.**

Anime lip sync is famously loose — mouth flaps on twos, three shapes, no accurate phonemes. If you chase photoreal lip sync you will produce uncanny mouths. If you ignore it, dialogue feels detached.

**Mitigation:** do it *deliberately coarsely*. Whisper gives word/character timings; map to 3 mouth shapes (closed / half / open) at 12 fps; let the character's head and body carry the performance. This is how anime actually looks and it hides TTS artefacts. `14_AUDIO.md`.

---

## P13 — Emotion ≠ expression label

**S1.**

A crying face is not sadness. Sadness is a delayed blink, a downward gaze, a pause before answering, a hand that stops moving, music that thins out. If the model is trained on "sad face" it will produce a sad *mask* pasted on a neutral body — the exact failure mode of every emotion-conditioned generator.

**Mitigation:** label and generate *sequences*, not faces. The unit is the **performance curve** across a shot: onset, hold, micro-shift, release. Body, breath, gaze, camera and sound are part of the label. The emotion critic scores the whole clip, not the frame (`16_EVALUATION.md`).

---

## P14 — There is no ground truth for "does this feel right"

**S2.**

You cannot compute whether a scene is moving. Metrics will happily reward a technically perfect, emotionally dead shot.

**Mitigation:** three-layer evaluation. (1) Automatic: identity, flicker, sync, prompt adherence. (2) Learned preference: a small reward model trained on your own pairwise comparisons. (3) Human: 5-point rubric, blind, by someone who did not build the shot. Only (3) can promote a shot to "done". Budget for it: ~10 minutes per shot.

---

## P15 — Long-form coherence

**S2.**

A film needs consistent geography, wardrobe, time of day, injuries, props, and knowledge state ("does she know he lied yet?"). Generative pipelines forget everything after one clip.

**Mitigation:** the **world model as database**, not as neural network. `characters`, `environments`, `props`, `timeline`, `event_graph` tables. Every shot is generated *from a query* against that state, and a continuity checker diffs the rendered shot against it (`13_DIRECTOR.md` §7). Memory is a schema problem, not a model problem.

---

## P15b — Style consistency across a film

**S2.**

Even with one LoRA, colour drifts between shots: warmer here, cooler there, line weight changes. A film must look like one film.

**Mitigation:** a fixed style card (palette, line weight, grain, bloom, LUT) applied in the *compositing* stage, not during generation. Grade after assembly. This is how real productions do it and it is nearly free.

---

## P16 — Memorisation and copyright leakage

**S1.**

Train on enough frames of a famous character and the model will reproduce it — including in ways that are legally indefensible and embarrassing ("your model generated a copyrighted character in a new film").

**Mitigation:** train on commissioned/synthetic originals for shipped models; keep NC research models separate and never release weights trained on Tier B; run a character-similarity check against a reference library of known characters before releasing any output; document the check. `20_LEGAL_ETHICS.md`.

---

## P17 — One person, one machine, no bus factor

**S1.**

This is a 6–18 month project with a single contributor. Illness, exams, motivation collapse, a corrupted 300 GB dataset — any of these ends it.

**Mitigation:** ruthless scope control (`17_ROADMAP.md` gates), checkpointed milestones that are demoable alone, everything scripted and reproducible, dataset manifests in git (not the data), and a documented "restart from here" state after every phase. Never leave the repo in a state that only you understand.

---

## P18 — Windows tooling fragility

**S3.**

CUDA + Windows + WDDM + Python 3.11 + a dozen research repos is a minefield: compiled wheels, `mmcv` builds, `flash-attn` unavailable, path length limits, symlink permissions, antivirus scanning model files, OneDrive syncing 60 GB of latents.

**Mitigation:** two isolated environments (torch stack + tools), no CUDA compilation from source unless unavoidable, short paths (`E:\am\`), OneDrive disabled for the project drive, pinned versions, and a `21_TOOLING.md` that records every command that worked. Prefer ONNX/GGUF builds. Accept that 15% of time is environment work and schedule it.

---

## P19 — Thermal throttling ruins long jobs

**S3.**

A 12-hour render on a laptop at 85 W will throttle. Overnight jobs can lose 30% throughput, and a crash at hour 11 loses everything.

**Mitigation:** resumable job queues (one job per shot directory, skip-if-exists), small units of work, temperature logging, and an external fan/cooling pad. Never run an 11-hour job without checkpointing every 10 minutes.

---

## P20 — Expectation management

**S2.**

The failure mode is not technical, it is narrative: you show a 6-second clip that looks great, everyone assumes the film is one month away, then the 12th shot reveals identity drift and the project is judged a failure. The gap between "impressive demo" and "watchable film" is where 95% of AI film projects die.

**Mitigation:** publish the acceptance criteria before the demo (`18_FIRST_OUTPUT.md`), show failures alongside successes, and never claim a duration you have not rendered end-to-end. The honest framing: **"this is a research engine that can direct a shot"**, not "an AI studio".

---

## P21 — Retake economics

**S2.**

At v1, expect 50–70% of generated shots to be rejected. Every rejection costs machine time *and* review time. If a shot costs 30 minutes of GPU and 10 minutes of review, and 60% are rejected, the effective cost per good shot is ~2.5× the nominal cost.

**Mitigation:** cheap-first ordering (generate 4 low-res candidates, pick one, then refine), automatic rejection via the critic (saves human time), and per-shot budgets with a hard cap ("three retakes, then redesign the shot"). Design shots that are easy to get right — that is a directing skill, and it is learnable.

---

## P22 — Model licence compatibility

**S2.**

Not every open model can be used commercially, and some forbid training derivatives. Examples relevant here: Illustrious XL is CreativeML OpenRAIL-M (commercial use permitted, use restrictions apply); NoobAI-XL forbids commercial use; LTX-2 uses a community licence; Sakuga-42M is NC; See-through is Apache-2.0; Wan2.1/2.2 are Apache-2.0. Mixing them creates a licence graph that must be tracked per model *and per output*.

**Mitigation:** a `LICENSES.md` register in the repo, one row per model/checkpoint with licence, commercial-use flag, derivative-training flag, and where its outputs may go. Any pipeline step that uses a restricted model tags the output. If the output is intended for release, only run it through the clean path.

---

## P23 — The 3D fantasy

**S2.**

"Recreate the whole environment in 3D with every detail of fog and dust" is the most seductive and least necessary part of the plan. Full 3D reconstruction of anime from 2D is not solvable at quality, and it is not needed: anime is *already* a 2.5D medium. Chasing volumetric 3D will consume months and produce worse images than a well-composited 2.5D plate.

**Mitigation:** reframe the requirement. "3D space" = **layers with depths + a camera with parallax + physically-derived atmosphere**. Fog is `exp(-βd)`, dust is particles at layer depths, god-rays are a radial blur through a depth mask. All of that is exact, cheap, and controllable — and it is what the audience actually perceives as depth. See `10_WORLD_3D.md`.

---

## P24 — Sound is half the performance

**S2.**

A perfectly animated grief beat with the wrong music reads as comedy. Most AI pipelines treat audio as an afterthought and then wonder why the scene is flat.

**Mitigation:** the script carries audio *intent* from the start: silence, room tone, music entry, breath. Mix in service of the performance: dialogue first, then silence, then music. Music is generated to a tempo/tension curve aligned to shot timings (`14_AUDIO.md`).

---

## 2.1 Ranking, one line each

| # | Problem | Severity | One-line mitigation |
|---|---|---|---|
| 1 | Compute/iteration latency trap | S1 | Layered keyframes, not per-frame diffusion |
| 2 | Data licensing | S1 | Three-tier provenance system |
| 3 | No emotion-performance corpus | S1 | Build 500 clips by hand — it is the contribution |
| 4 | Emotion subjectivity | S2 | Cue-first labelling, κ filtering |
| 5 | Identity drift | S1 | Character as asset + embedding gate |
| 6 | Temporal boil | S1 | Keys + warp + composite, never re-diffuse |
| 9 | Anime depth ambiguity | S1 | Train our own depth model on synthetic GT |
| 13 | Expression ≠ performance | S1 | Sequence-level labels and critique |
| 16 | Memorisation | S1 | Synthetic/commissioned training data only |
| 17 | Solo bus factor | S1 | Gates, checkpoints, reproducibility |
| 23 | 3D fantasy | S2 | 2.5D + analytic atmosphere |
| others | — | S2/S3 | See entries |

## 2.2 Kill criteria

Written down now so they are not rationalised later:

- If after 6 weeks the pipeline cannot produce **one** 8-second shot with stable identity and no visible boil, stop and re-scope to "scene analysis + previz tool".
- If the depth model cannot beat Depth Anything V2 on a 50-frame anime test set, drop it and use the pretrained model with a layer-ordering heuristic instead.
- If 500 annotated clips cannot be produced in 60 hours of work, reduce to 150 and accept a weaker critic.
- If per-shot GPU time exceeds 45 minutes at 640×360, the architecture is wrong; redesign before adding shots.
- If more than 70% of shots are rejected after three retakes, the shot grammar is wrong; simplify the cinematography, not the model.

---

## Development test workflow — state at 2026-12-26

**Working state.** Problems with code and a measurement behind them today:

- **P1 (compute ceiling / architecture trap).** The 2.5D layered path avoids
  per-frame diffusion: 0.181 s/frame at 1280×720 for a five-to-six-plate
  scene, measured over 468 frames.
- **P5 (character identity drift).** Only mitigated, not solved: the
  `{character}` prompt template with a fixed character seed in
  `anime_mind/identity.py` plus deterministic keys; no face/identity model.
- **P6 (temporal consistency / line boil).** The shot QC flicker metric
  measures structural frame-to-frame change along the camera path; the subject
  is one rigid plate so it does not internally deform.
- **Disocclusion / invented pixels.** The backplate is row-filled only under
  the solid matte core (`matte >= 0.5`), and `exposed_fill` measures how much
  of it actually becomes visible; rest frames reproduce the key.
- **Matte leak on busy backgrounds.** ISNet now runs on the unenhanced
  `matte_key`; the 72.78 % vs 24.05 % coverage leak is asserted as a
  regression case, and the rooftop shot passes QC at 24.1 % subject coverage.
- **Un-premultiplication / clipping.** The subject plate un-premultiplies
  against the backplate; the synthetic test bounds the error at 6e-8, and the
  real rooftop rest-frame identity error is 0.00087 mean / 0.00013 hot
  fraction.

Still open with no code and no test: P2 (licensing), P3 (emotion-labelled
corpus), P4 (annotation subjectivity), P7 (hands/teeth/profile faces — the
borrowed generator is unchanged). This document's problem list is broader than
the implemented mitigations; do not read a passing matrix as closing a
problem.

**What verifies this document.**

- `qc` (8 cases) and the QC-gated real shots in `real-pipeline` (rooftop,
  `--no-matte`, depth-band, environment key) cover identity, flicker,
  exposed fill and invented-mask measurement.
- `plates` (14 cases) covers seam continuity, hole thresholds,
  un-premultiplication and drop-below behaviour.
- `identity` (5 cases) covers the prompt/seed template.
- `real-models` covers the ISNet coverage behaviour on plain vs enhanced keys.
- `selftest.py` covers the earlier fixes (fog depth field, seams, subject
  un-premultiply).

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
