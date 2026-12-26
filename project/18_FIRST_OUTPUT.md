# 18 — The First Output

This is the answer to "how should I expect the first output to look". Not a promise, a forecast — with the specific failure modes you should expect and how to judge whether the result is a success anyway.

## 18.1 The target: `v0.1 — "The Window"`

A 28-second scene. One location, two characters, one emotion, one dialogue exchange, one silence.

| Property | Value |
|---|---|
| Duration | 26–30 s |
| Shots | 5 |
| Characters | 2 (one principal, one partial) |
| Resolution | 640×360 native → 1280×720 upscaled |
| Frame rate | 12 fps keys → 24 fps delivery |
| Audio | 2 dialogue lines, room tone, one music cue that drops out |
| Emotion arc | calm → guilt → hurt (suppressed) → determination |
| Camera | 2 static, 1 push-in, 1 pan, 1 pull-back |
| Environment | classroom, late afternoon, dust in light |

### Shot list

| # | Dur | Shot | Content | Audio |
|---|---|---|---|---|
| 1 | 5.0 | WS static | empty classroom, dust, long shadows | room tone, clock |
| 2 | 6.5 | MS push-in | Ken at the window, back to camera, then 3/4 | "You already knew, didn't you." |
| 3 | 4.8 | CU static | Aoi, 3/4, gaze down, blink held, no mouth movement | silence |
| 4 | 2.4 | CU hold | same framing, breath only, no camera move | room tone only |
| 5 | 9.0 | WS static | from behind: she leaves frame, he stays; he does not move | footsteps, door, music enters at 6.0 |

Note what is *absent*: no profile face, no hands in frame, no crowd, no camera orbit, no rain, no fast motion. That is not laziness; it is the shot grammar being chosen to match what the pipeline can actually do (`03_PROBLEMS.md` P7).

## 18.2 The ladder to it

Do not attempt the scene first.

| Step | Output | Purpose | Expected time |
|---|---|---|---|
| **0.1a** | one still, 640×360, character + background | prove image + identity | 1 day after P4 |
| **0.1b** | 3 s loop, one character, blink + breath + 40 px pan | prove warp + composite | 2–3 days |
| **0.1c** | 8 s single shot with dialogue | prove performance + sound | 3–5 days |
| **0.1d** | the 28 s scene | prove direction | 1–2 weeks |

Each step is a gate. If 0.1b boils, 0.1c will be worse, not better.

## 18.3 What it will actually look like

Honest forecast, component by component. This is the most useful table in the document.

| Component | Expected quality at v0.1 | Why | Mitigation |
|---|---|---|---|
| **Background plate** | good — often the best-looking element | stills are easy; no temporal cost | spend time here, it carries the frame |
| **Character design** | good in front/3-4 | LoRA + clean sheet | avoid profiles |
| **Line quality** | acceptable, slight softness | SD1.5/upscaler | upscale + light sharpen, do not overdo |
| **Face at rest** | convincing | expression bank | |
| **Face in transition** | the weak point — 1–3 frames of wobble | blending layers + warp | slow the transition, hide in a blink or a cut |
| **Eyes** | good, occasionally asymmetric | generation variance | gate + retake |
| **Hair** | stable but stiff | rigid layer warp | add small noise deformation |
| **Hands** | bad → not shown | known failure | keep out of frame |
| **Body motion** | limited but readable | 2.5D warp | write shots with little body travel |
| **Camera** | convincing parallax | depth + layers | keep under 10% disocclusion |
| **Fog/dust** | surprisingly good | analytic | |
| **Colour/grade** | good and consistent | post LUT | |
| **Boil** | low on static shots, visible on moving hair | keys + warp | boil test, reject if > 0.03 |
| **Dialogue** | clear, slightly "read" | TTS | emotion prosody + pauses |
| **Lip sync** | coarse but acceptable | 3 mouth shapes | do not zoom into the mouth |
| **Music** | generic but functional | ACE-Step | use dropout, not swell |
| **Mix** | better than most AI films | deliberate | room tone + ducking |

### The three things that will look wrong

1. **The moment of emotional change.** Everything before and after is fine; the 6–10 frames where the expression shifts will look slightly synthetic. This is physics of the pipeline, not a bug. Hide it: cut on it, or put it under a blink.
2. **Any body movement across more than half the frame.** Warping a flat plate has limits. Write shots where people mostly stand, sit, turn their head, or walk away from camera.
3. **The cut from shot 4 to 5.** Wide shots expose the layer stack. Expect the parallax to be slightly too strong or too weak on the first try; tune `parallax_factor` per layer.

## 18.4 What "good" means at this stage

Not "this could be on TV". The bar is:

> A stranger watches it once and says "that was sad" — without being told what to feel, and without asking why the face changed.

If they say "that's impressive for AI", it failed. If they say "she should have said something", it worked. The second reaction is the entire product thesis.

## 18.5 Pass/fail checklist

| Check | Pass condition |
|---|---|
| Identity | cosine ≥ 0.75 on every key; grid test 18/20 |
| Boil | warp error ≤ 0.02, edge IoU ≥ 0.85 |
| Emotion | 4/5 raters name "hurt" (or an allowed blend) |
| Restraint | 3/5 raters say she is hiding something |
| Transition | 3/5 raters describe what changed |
| Sync | mouth offset ≤ 80 ms |
| Cut | no cut feels accidental; the hold reads as intentional |
| Silence | scene survives with music muted |
| Rubric | ≥ 3.5 average, no dimension < 3 |

**6 of 9 is a real result.** 9 of 9 at v0.1 is unlikely and would suggest the tests are too easy.

## 18.6 Expected failure rate

At v0.1, expect:

- **4–6 attempts per shot**, 2–4 hours of human time per shot including review.
- **~50% of shots rejected** on the first render.
- **1 shot per scene that cannot be fixed** and must be redesigned (usually the one with body movement).
- **Total: 3–6 working days** for the 28 s scene once the pipeline exists, and **2–4 weeks** including building the pieces.

If you are getting 1 shot per day at this stage, you are on schedule. If you are getting 10, you are not testing hard enough.

## 18.7 What comes after v0.1

Only after the checklist passes:

| v0.2 | 60 s, 6–8 shots, third character enters | continuity across characters |
| v0.3 | 3 min, two locations, music theme | world consistency |
| v0.4 | 5 min, real arc, titles | pacing and structure |
| v1.0 | 30 min | production |

Each step tests a *new* failure class: v0.2 tests two-character interaction, v0.3 tests location change, v0.4 tests narrative memory. Do not skip; each one will break something you did not expect.

## 18.8 The expectation trap

The most likely way this project "fails" publicly is not technical. It is this sequence:

1. You show a 6-second clip that looks great.
2. Everyone assumes the film is close.
3. You ship 40 more seconds and the identity drifts in two shots.
4. The project is judged as a failure, even though it advanced enormously.

Defend against it by publishing **the checklist and the failure list alongside the clip**, and by never showing a shot you cannot reproduce. The docs in this folder exist partly so that the honest framing is already written down.

## 18.9 The sentence to judge v0.1 by

> "It is not a film. It is the first time the machine held a character still long enough to feel something."

That is the milestone. Everything else is repetition, and repetition is a solved problem — just a slow one.

---

## Development test workflow — state at 2026-12-26

**Working state.** The artifacts that actually exist today are smaller than
the v0.1 "The Window" target in this document:

- **Four-key scene** — `E:\am\work\scene4\scene.mp4`: the four generated keys
  (`sc_road`, `sc_station`, `sc_classroom`, `sc_rooftop`) cut into 19.5 s with
  dips and a cut, 1280×720, 24 fps, 468 unique frames, **84.8 s to render
  (0.181 s/frame)**, `--qc` PASS on every shot (rooftop: identity 0.00087
  mean / 0.00013 hot, flicker 0.0060/0.0087, exposed fill 0.0048).
- **Random-prompt single shot** — seed 39861, "anime girl kneeling in a field
  of white flowers at dawn, morning mist, hair in the wind, serene
  expression": key generated in 72.5 s (2.68 s/UNet step); shot build 6.1 s,
  5 plates, subject 24.9 %; QC PASS (identity 0.00055, flicker 0.0024/0.0035,
  exposed fill 0.0005); 4.0 s shot = 96 unique frames in 22.2 s
  (0.231 s/frame) → `E:\am\work\random\random.mp4` + `sheet.png`.

What is not there yet: the scripted beats, character acting/expressions,
dialogue and audio, multiple key drawings per shot (these are single-key 2.5D
moves), and the 28 s v0.1 structure. The three things expected to look wrong
still apply: single-key parallax rather than true animation, prompt+seed
identity rather than face-preserving identity, and a silent video track.

**What verifies this document.**

- `real-assets`: the four keys and manifest exist at 768×448 with seeds
  11/22/33/44 and DirectML recorded; `keys_example.json` resolves to the
  recorded prompts/seeds; `scene_example.json` still describes the 19.5 s
  four-shot scene with `[dip, cut, dip]`; the random case's key, `case.txt`
  and 4.0 s scene spec are intact.
- `real-pipeline`: real shots build with the documented plate counts and pass
  QC; `qc` and `render` cover the gate and the encoder.
- The scene-level figures (84.8 s, 0.181 s/frame, 468 frames) are recorded in
  `25_BUILD_LOG.md` §15.6–15.7 and §16 from the actual render, not re-run by
  the fast suite (which uses small synthetic frames).
- Not covered: the v0.1 script itself, because it has not been produced.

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
