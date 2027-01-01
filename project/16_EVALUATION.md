# 16 — Evaluation

If you cannot measure it, you will ship something that looks impressive in a thumbnail and dies on a phone screen at 2 a.m.

Evaluation here has three layers: **mechanical** (does it hold together), **learned** (does it match our taste), **human** (does it land). Only the third one can promote a shot to "done".

## 16.1 The metric suite

| ID | Metric | Measures | Method | Gate |
|---|---|---|---|---|
| E1 | Identity cosine | same character | face embed vs reference | ≥ 0.75 (min over keys) |
| E2 | Identity grid | identity across angles | 20 shots, human "same person?" | ≥ 18/20 |
| E3 | Temporal warp error | flicker/boil | flow-warped L1 between consecutive frames | ≤ 0.02 |
| E4 | Static-region drift | background melt | L1 on regions masked as static for 8+ frames | ≤ 1.5/255 |
| E5 | Line stability | line shimmer | edge-map IoU between consecutive frames | ≥ 0.85 |
| E6 | Emotion top-k | intended emotion present | critic + human | top-2 ≥ 80% |
| E7 | Readability | can a human name it | 5 raters, 12-way list | ≥ 4/5 agree |
| E8 | Transition clarity | did something change | 5 raters, open question | ≥ 3/5 describe it |
| E9 | Restraint | is it hiding something | 5 raters, yes/no on suppressed beats | ≥ 3/5 yes |
| E10 | Lip sync offset | audio/visual alignment | cross-correlation of mouth openness and VAD | \|Δ\| ≤ 80 ms |
| E11 | Camera plausibility | does the space hold | human A/B vs a static plate | ≥ 70% |
| E12 | Composition | subject placement | distance from intended third/centre | ≤ 0.08 frame width |
| E13 | Continuity | scene consistency | diff vs `continuity_state` | all checks pass |
| E14 | Aesthetic | does it look good | small preference model + human | ≥ 3.5/5 human |
| E15 | Prompt adherence | did it follow the spec | VLM check of listed attributes | ≥ 85% attributes |
| E16 | Cut quality | do cuts feel intentional | human, per cut | ≥ 4/5 |
| E17 | Audio mix | intelligibility, balance | LUFS + human | dialogue −16 ±2 LUFS, no masking complaints |
| E18 | Coherence (scene) | does the scene make sense | human rubric | ≥ 4/5 |

A shot passes when **E1, E3, E5, E7, E13, E17** all pass and no other metric is below its "warn" level.

## 16.2 The boil test (E3–E5)

The single most important automatic test, because boil is what makes AI anime unwatchable.

```
for t in 1..T-1:
    warp  = flow(frame[t-1] → frame[t])
    err   = mean(|frame[t] - warp(frame[t-1])|) restricted to low-motion pixels
    edge  = IoU(edges(frame[t]), warp(edges(frame[t-1])))
```

Interpretation:

| Value | Meaning |
|---|---|
| warp err < 0.01, edge IoU > 0.90 | clean |
| 0.01–0.02, 0.85–0.90 | acceptable, slight shimmer |
| 0.02–0.04, 0.75–0.85 | visible boil — fix or reject |
| > 0.04, < 0.75 | unwatchable |

Note: high values on *moving* regions are normal. Restrict to static regions using the layer masks, or you will measure motion and call it boil.

## 16.3 The identity grid (E2)

The test that catches drift better than any number:

1. Generate 20 shots of one character: front, 3/4, profile, back, close, medium, wide, low angle, high angle, side-lit, backlit, in 3 locations, 4 expressions.
2. Shuffle, lay out on a grid, no labels.
3. Ask 3 people who have not seen the character: "how many different people are in this image?"
4. Correct answer: 1.

Failure modes this catches that cosine does not: consistent-but-wrong (the LoRA converged on a different face), palette drift, and age/proportion shifts.

## 16.4 The readability test (E7)

Protocol, because informal testing is worthless:

- 5 raters, none of whom built the shot.
- Muted, 3 s clip, no context, no title.
- Forced choice from the 12 primaries.
- Allowed to answer "cannot tell" (recorded separately, and it counts as failure).

Pass: ≥ 4/5 choose the intended emotion **or** a listed blend member. "Cannot tell" is never a pass.

Why muted: audio carries emotion too easily, and we are testing the animation.

## 16.5 The restraint test (E9)

For any beat with `suppression ≥ 0.6`:

> "Is this character trying to hide how they feel?"

Pass: ≥ 3/5 yes.

This test exists because it is the one thing that separates this project from every emotion-conditioned generator. A system trained to maximise expressed emotion will fail it 100% of the time, and will look impressive in every other test.

## 16.6 The cut test (E16)

Take the assembled scene, mute it, and watch it three times:

1. **First pass — legibility.** Can you follow who is where and what changed? If not, the coverage is wrong (missing establishing or reaction shot).
2. **Second pass — rhythm.** Do cuts land on movement or on the end of a thought? Count the cuts that feel early or late.
3. **Third pass — necessity.** For each shot, ask "what would be lost if this were removed?" If the answer is nothing, remove it.

A scene with two unnecessary shots is 15% too long and feels slow, even if every individual shot is beautiful.

## 16.7 The silence test

Play the scene with **no music**, only dialogue and ambience.

- If it still works, the performance is real and the music is enhancement.
- If it collapses, the music was doing the acting, and the animation is decoration.

Run this before final mix. It is uncomfortable and it is the most honest test in the document.

## 16.8 Human rubric (the only one that can pass a shot)

Score 1–5, per shot, by a reviewer who did not build it:

| Dimension | 1 | 3 | 5 |
|---|---|---|---|
| **Identity** | different person | recognisable, some drift | unmistakably the same |
| **Performance** | no acting, mask-like | readable but generic | specific, restrained, human |
| **Motion** | slideshow or mush | acceptable | deliberate timing, holds |
| **Space** | flat, pasted | some depth | convincing parallax and air |
| **Craft** | obvious artefacts | minor issues | clean lines, no boil |
| **Sound** | detached | functional | carries the scene |
| **Feeling** | nothing | mild | lands |

A shot is "done" at ≥ 4 average with no dimension below 3. A scene is "done" at ≥ 4 average with no shot below 3.

## 16.9 The golden set

Freeze 20 prompts + 6 shot specs **before** you start iterating, and never change them. Run them after every model or pipeline change.

```
golden/
├── prompts/01_front_neutral.json … 20_profile_angry.json
├── shots/01_two_shot_dialogue.json … 06_hold_silence.json
└── expected/  (the human-approved best result for each, once you have one)
```

Without a frozen set, every improvement is anecdotal. With one, a regression is visible in ten minutes.

## 16.10 Regression testing

After any change to models, prompts, or compositing:

```
run golden set → compute E1,E3,E5,E6,E14,E15 → compare to last run
```

Alert if any metric drops more than 5% relative. Most "improvements" to a generative pipeline break something else, and you will not notice for weeks without this.

## 16.11 Statistical honesty

With 20 shots, a "90% pass rate" has a 95% confidence interval of roughly 68–99%. Do not claim precision you do not have.

Rules:

- Report counts, not just percentages ("18/20", not "90%").
- For human tests, report per-rater results, not only the mean.
- Never compare two systems on fewer than 20 paired samples.
- Keep the raw data. A metric you cannot recompute is a rumour.

## 16.12 What automated metrics cannot do

- Tell you a shot is boring.
- Notice that a performance is technically correct and emotionally empty.
- Judge whether a cut serves the story.
- Recognise cultural specificity (a Japanese school corridor that reads wrong).

Any pipeline that gates entirely on metrics will optimise toward a technically flawless, lifeless film. That is why E7–E9 and the rubric exist, and why a human must sign off.

## 16.13 Evaluation cost

| Item | Time per shot |
|---|---|
| Automatic metrics | ~20 s |
| Readability (5 raters) | 10 min |
| Rubric (1 reviewer) | 6 min |
| Scene-level cut/silence tests | 15 min per scene |

Budget **~15 minutes of human time per shot**. For a 200-shot film that is 50 hours of review. It cannot be avoided; it can only be scheduled.

## 16.14 The one-number summary (for tracking, not for deciding)

If you want a single figure to watch over months:

```
Q = 0.25·E1_norm + 0.20·(1−E3_norm) + 0.20·E7 + 0.15·E9 + 0.20·rubric_mean/5
```

It is useful for trend lines. It is dangerous as a target, because it can be gamed by making faces bigger, emotions broader, and motion slower. Use it to see whether the project is improving, never to decide whether a shot ships.

---

## Development test workflow — state at 2026-12-26

**Working state.** The automatic **shot QC gate** is implemented
(`anime_mind/qc.py`, wired into `scene.py --qc` and exiting non-zero on
failure; the report is stored under `per_shot[].qc` in the metrics JSON).
Three deterministic measurements on the built plate stack with atmosphere
passes off:

- **identity** — rest frame vs delivery key: mean, p99, max, and hot fraction
  (pixels differing by > 0.2); gates `identity_mean 0.005`,
  `identity_hot_frac 0.005`.
- **flicker** — mean / p95 / max absolute difference between consecutive
  sampled frames along the camera path; gates `flicker_mean 0.010`,
  `flicker_max 0.020` (zero for a single sample, not NaN).
- **exposed_fill** — max fraction of the frame where a moved foreground
  reveals the hole `fill_behind` invented in the backplate; gate
  `exposed_fill_max 0.050`.

Measured on the real shots: rooftop identity 0.00087 mean / 0.00013 hot
fraction, flicker 0.0060/0.0087, exposed fill 0.0048 — PASS; the other three
keys in the 19.5 s scene: identity 0, flicker 0.0014–0.0040 mean, exposed fill
0. All four PASS. The 289-case matrix is the engineering regression suite;
`selftest.py` (60 checks) remains the original regression gate. A small
**learned quality critic** (`anime_mind/learned.py`, `tools/critic.py`) was
added on 2027-01-01: 12 image features + NumPy ridge regression (quality 0..1)
and logistic regression (pass probability), trained on composite synthetic
degradations of the five keys (held-out R² 0.951, accuracy 1.000; all five
keys pass, originals outrank degraded copies 5/5). It is supervised quality
scoring, not an emotion critic and not an RL reward. Not implemented: human
readability/restraint/cut tests, cross-pose identity grid, emotion-critic
correlation, audio evaluation, aesthetic scoring — most of E1–E18 in this
document are still plan.

**What verifies this document.**

- `qc` (8 cases): identity error zero for equal frames and flags hot pixels;
  invented mask equals the filled hole; exposed fill zero for a single layer,
  zero at rest, positive under subject motion (0.0065); a clean synthetic shot
  passes `measure_shot` with all report keys and samples=4; a stricter
  threshold fails and lists the failure; single-sample flicker is 0; the five
  thresholds are exposed.
- `real-pipeline`: rooftop, `--no-matte`, depth-band and environment shots run
  `measure_shot` on real stacks and assert PASS.
- `cli`: `scene.py --help` exposes `--qc` and `--qc-samples`; `selftest.py`
  exits 0 with 60 checks; `testcases.py --list` reports 256 + 33 = 289.
- `ml` (107 synthetic + 6 real): features, standardiser, ridge, logistic,
  degradations, dataset, CriticModel persistence/validation, determinism, CLI
  and the trained critic on the five real keys.
- Not covered: the human-side metrics or emotion labels.

### Test workflow (common to all 25 documents)

The plan in this document is checked against the running code by one named
matrix, `engine/tools/testcases.py`. Measured on the build machine
(Windows, RTX 3050 Laptop 6 GB, `E:\am\.venv`, Python 3.11.9, ONNX Runtime
1.24.4 DirectML, no PyTorch) on 2027-01-01: **289 cases, 289 passed, 0 skipped,
0 failed** — 256 synthetic cases in ~30 s (no model files, no GPU needed) and 33
real-model cases with `--real` (report `E:\am\work\tests\report_ml2.json`).

```bat
:: fast gate: 256 synthetic cases, no model files
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py

:: full gate on this machine: adds 33 real-model cases on E:\am
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --real ^
  --json E:\am\work\tests\report_ml2.json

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
`qc` 8, `scene` 14, `render` 10, `cli` 7, `ml` 107 (256); real `real-assets` 7,
`real-models` 10, `real-pipeline` 10, `ml` 6 (33). Every case prints its measured
value; a case whose models or keys are missing reports `skip` instead of
`fail`; the runner exits non-zero on any failure. The synthetic suite is the
commit gate; `--real` is the gate for pipeline changes on this machine. Full
details and the bugs the matrix caught are in `engine/README.md` and
`25_BUILD_LOG.md` §16.
