# 08 — Emotion Model

This is the research core of ANIME-MIND. Everything else is infrastructure built to serve it.

## 8.1 What we are actually modelling

We do **not** model a character's inner state. That is unobservable, and any system claiming to read it is lying to itself.

We model **performance**: the visible, audible, timed behaviour that a skilled animator and voice actor produce so that an audience *infers* an inner state. Concretely:

> A performance is a time-varying vector of expressive parameters, driven by an intended emotion, shaped by how much the character is trying to hide it, and constrained by the character's body and the shot's camera.

That definition is trainable, annotatable, measurable and generateable. "Sadness" is not.

## 8.2 Representation

### Axes

| Axis | Range | Purpose |
|---|---|---|
| `emotion` | 12 primaries | Category |
| `blend` | up to 3 secondaries with weights | Real feelings are mixed |
| `intensity` | 0–1 | How strong the feeling is |
| `suppression` | 0–1 | How hard the character fights it |
| `visibility` | 0–1 | How much reaches the screen |
| `onset` / `hold` / `release` | seconds | Shape over time |
| `style` | enum | How it moves through the body |
| `context` | free text | Why (used by the director, not the critic) |

### The twelve primaries (chosen for drama, not for Ekman)

| # | Emotion | Typical anime expression | Common mis-generation |
|---|---|---|---|
| 1 | **joy** | eye crinkle, cheek raise, open posture, lifted chin | permanent grin, no eyes change |
| 2 | **sadness / grief** | inner brow up, lids heavy, gaze down, shoulders drop | crying face with neutral body |
| 3 | **anger** | brow down+in, jaw set, nostril flare, stillness | shouting, red face, exaggerated |
| 4 | **fear** | lids wide, brow up+in, lips part, body retreat | frozen doll eyes, no breath |
| 5 | **surprise** | brow full up, mouth open, 3–6 frame hold | long hold, turns into joy |
| 6 | **disgust / contempt** | nose wrinkle, upper lip raise, chin lift, half-lid | cartoon sneer |
| 7 | **embarrassment** | blush, gaze aversion, hand to face, shoulder hunch | blush with relaxed everything |
| 8 | **shame / guilt** | head down, eyes closed, chest collapse, swallow | sadness clone |
| 9 | **affection** | soft lids, small smile, lean in, breath slows | romantic glow, no acting |
| 10 | **longing** | gaze off-screen, still, half-open mouth, hand hover | staring blankly |
| 11 | **relief** | exhale, shoulders release, eyes close briefly | smile only |
| 12 | **determination** | brow low+straight, jaw forward, gaze fixed, fist | anger clone |

**Blends that matter most in this genre:** `bittersweet` (joy+sadness), `angry_grief`, `fearful_hope`, `relieved_sad`, `affectionate_embarrassment`, `contemptuous_pity`. These are where generic generators fail hardest and where the project can visibly win.

### Suppression, the defining mechanic

Anime drama lives in restraint. A character at intensity 0.9 with suppression 0.85 shows almost nothing — except **leakage**:

- a blink that lasts 4 frames too long
- a swallow
- one knuckle whitening
- a breath held 0.3 s too long
- a gaze that leaves and returns
- a single line of dialogue delivered 0.2 s late

Our performance model must have an explicit leakage channel, because a model trained only on "expression intensity" learns that suppressed emotion = neutral, which is the opposite of the truth.

```
visibility ≈ intensity × (1 − suppression) + leakage(intensity, suppression)
leakage = κ · intensity · suppression²      (κ ≈ 0.25, tuned)
```

This tiny equation is worth more than a bigger model. It is what makes a generated shot read as *acting* instead of *emoting*.

## 8.3 Performance grammar

The rules below are distilled from how anime actually directs performance. They are the priors that go into the prompt compiler and the critic.

### Timing

| Rule | Values | Why |
|---|---|---|
| Default drawing rate | on twos (12 fps) | anime norm; "on threes" for stillness |
| Reaction delay | 4–10 frames after the stimulus | real reactions are not instantaneous |
| Surprise hold | 3–6 frames frozen, then move | the freeze *is* the surprise |
| Anger build | ≥ 1.5 s from cue to peak | sudden anger reads as comedy |
| Grief onset | 0.8–3 s, often after the line ends | people absorb before they break |
| Hold before release | 0.5–2 s of stillness | the audience needs time to feel it |
| Cut on movement | cut 2–4 frames into a new action | hides the cut, keeps energy |
| Cut on stillness | possible, but only after ≥ 1.5 s of hold | otherwise it feels like a mistake |
| Blink rate under stress | 0.3× normal (staring) or 2× (panic) | blink is the cheapest emotion cue |

### The `ma` (間) rule

Silence is a shot, not a gap. When a performance lands, **do not cut, do not score, do not move the camera**. Let it breathe for 1.5–3 s. The director must be able to schedule `hold` beats explicitly:

```json
{"kind": "hold", "duration": 2.4, "audio": "room_tone_only", "camera": "static"}
```

A generator that cannot produce stillness cannot produce emotion.

### Body before face

Anime often shows the body or a detail first, then the face. Shot order for a reaction beat:

1. insert (hand, foot, object, background)
2. body (shoulders, back)
3. face (the payoff)

This is cheaper to generate (no complex facial articulation until the payoff) **and** better cinema. Build it into the default shot grammar.

### What not to overuse

Anime iconography — anger veins, gloom lines, sweat drops, sparkle eyes — is genre-marked and reads as comedy or parody outside its register. Use at most once per film, only for genuine comedic relief, and never in a scene whose job is sincerity. The critic should penalise iconography in serious beats.

## 8.4 Cue vocabulary (closed list, versioned)

Cues are the atom of annotation. They are observable, so they are reliable.

**Facial (24):** `brow_inner_up`, `brow_outer_up`, `brow_down_in`, `brow_straight_low`, `lid_upper_raise`, `lid_upper_drop`, `lid_lower_raise`, `lid_lower_tight`, `pupil_dilate`, `pupil_constrict`, `gaze_down`, `gaze_down_away`, `gaze_off_screen`, `gaze_fixed`, `gaze_shift_slow`, `mouth_corner_up`, `mouth_corner_down`, `mouth_corner_tight`, `mouth_open_slight`, `mouth_open_wide`, `lip_press`, `jaw_drop`, `blush`, `tears_well`.

**Body (16):** `shoulders_drop`, `shoulders_raise`, `shoulders_back`, `chest_collapse`, `spine_straighten`, `head_down`, `head_turn_away`, `head_tilt`, `chin_lift`, `hand_fist`, `hand_hover`, `hand_to_face`, `hand_still`, `step_back`, `weight_shift`, `knee_bend`.

**Breath (4):** `inhale_hold`, `exhale_slow`, `breath_shallow`, `breath_catch`.

**Voice (6):** `volume_drop`, `volume_spike`, `pitch_low`, `pitch_rise_crack`, `rate_slow`, `tremor`.

**Camera (6):** `slow_push_in`, `pull_out`, `static_hold`, `off_center_isolation`, `low_angle_pressure`, `rack_focus_away`.

**Sound (5):** `music_dropout`, `music_swell`, `ambience_alone`, `sfx_detail`, `total_silence`.

**Timing (6):** `delayed_reaction`, `frozen`, `held_frame`, `slow_onset`, `fast_onset`, `cut_on_movement`.

Closed vocabulary means: no free-text cues in training. If something new is needed, the vocabulary is versioned and relabelled — deliberately, not accidentally.

## 8.5 The three models

### M1 — Emotion Reader (the critic)

**Job:** given a clip, output emotion distribution, blend, intensity, suppression, and cue presence.

**Architecture (small, trainable on 6 GB):**

```
frames (8 × 224²) → CLIP ViT-B/16 (frozen, or fine-tuned last block)
                 → temporal transformer (2 layers, 8 heads)
                 → heads: 12-way emotion, 6-way blend, 3 regression (intensity,
                   suppression, visibility), 24-way cue multi-label
```

~25 M trainable. Batch 8 clips of 8 frames at 224² fits in ~4 GB with AMP.

**Training data:** your 500–800 annotated clips + EmoVid (cartoon subset) + anime FER sets (frame-level auxiliary). Split by show.

**Why it matters:** it turns "does this feel right?" into a number you can optimise, and it powers automatic rejection in the director loop.

**Target performance:** macro-F1 ≥ 0.55 on 12 classes (chance 0.08), ≥ 0.70 on 6 coarse classes, cue mAP ≥ 0.60. Human ceiling on the same task is roughly 0.70–0.80 because annotators disagree.

### M2 — Performance Predictor

**Job:** given (scene context, character card, previous emotional state, dialogue line, shot scale, duration) → performance curves.

**Start:** rules + an LLM. A local Qwen3-4B/8B with the cue vocabulary as a constrained output schema, few-shot prompted with 30 hand-authored examples. This gets you 70% of the way and is debuggable.

**Later:** a small seq2seq (or diffusion over curve parameters) trained on `(context → curves)` pairs from your annotations. Only worth doing after 500+ labelled clips; before that, the LLM + rules is better and faster.

**Hard constraints the predictor must obey:**
- curve values in range; no impossible combinations (`mouth_open_wide` + `lip_press`)
- transition durations from the grammar table
- total silhouette change per 2 frames below a threshold (no popping)
- if `suppression > 0.6`, at least one leakage cue present
- if the shot is `static_hold`, curves may not move after onset

### M3 — Preference Head

**Job:** rank two versions of the same shot by "does this performance land".

**Architecture:** frozen CLIP-L or ViT-L features over 4 frames + a 2-layer MLP over the pair; Bradley–Terry loss. ~5 M trainable.

**Data:** every accept/reject decision the director makes is a training pair. You will generate thousands for free just by producing the film. This is how the system improves without new labels.

**Caution:** preference models reward whatever you rewarded. If you always reject "too subtle", it will learn to mug. Keep a held-out human rubric and check the correlation every month.

## 8.6 Prompt compilation

The bridge from emotion spec to pixels. For image generation, curves are reduced to a **keyframe description**:

```python
def compile_key(char, curve_state, style, shot):
    tags = []
    tags += cue_to_tags(curve_state)            # "furrowed brows", "eyes downcast"
    tags += shot_scale_tags(shot.scale)         # "upper body", "close-up face"
    tags += style_tags(style)                   # "cel shading, clean lineart"
    tags += ["1girl" if char.sex=="f" else "1boy", char.trigger]
    neg  = NEG_BASE + shot_scale_negatives(shot.scale)
    return {"positive": ", ".join(tags), "negative": neg,
            "cfg": cfg_for(shot), "steps": steps_for(shot)}
```

Two rules:

1. **Describe cues, never emotions.** "Brows drawn together, gaze lowered, mouth pressed" beats "sad" by a wide margin on every anime model, because models are trained on tags, not feelings.
2. **One character per prompt.** Multi-character prompts produce identity soup. Compose characters as separate layers (`11_CHARACTER_SYSTEM.md`).

## 8.7 Evaluation of emotion (the part most projects skip)

Four tests, run on every candidate shot:

| Test | Method | Pass |
|---|---|---|
| **Readability** | Show a muted 3 s clip to 5 humans; ask for the emotion from a 12-item list | ≥ 4/5 agree with the intended emotion, or with an allowed blend |
| **Transition** | Show the full clip; ask "what changed?" | ≥ 3/5 describe the intended change without prompting |
| **Restraint** | For suppressed events, ask "is the character hiding something?" | ≥ 3/5 yes. This detects mugging. |
| **Automatic** | M1 critic on the rendered clip | predicted emotion in top-2; suppression within ±0.25 |

The **restraint test** is the one that separates this project from every emotion-conditioned generator. Most systems fail it badly, because they equate emotion with expression amplitude.

## 8.8 Failure modes and their signatures

| Failure | Looks like | Cause | Fix |
|---|---|---|---|
| **Mugging** | every emotion at 10/10, constant motion | training on expression labels only | suppression channel + restraint test |
| **Whiplash** | emotion changes in 2 frames | no transition supervision | enforce onset ≥ 6 frames |
| **Mask acting** | face changes, body doesn't | frame-level training | body cues in the label + critic |
| **Dead eyes** | expression correct, gaze static | no gaze curve | gaze is a required curve |
| **Emotion soup** | blends average to neutral | averaging labels | explicit blend labels, never mean |
| **Cultural mismatch** | western sitcom acting in a Japanese frame | dataset skew | restrict to the genre/region of the target |
| **Label noise** | model learns annotator habits | one annotator | double-annotate 10%, κ filter |
| **Iconography** | sweat drops in a grief scene | tag leakage | negative prompt + critic penalty |

## 8.9 The first experiment

Do not build the full model first. Run this in week 2–3:

> Take 40 clips (2–6 s) spanning 8 emotions. Hand-label cues only. Build a cue→emotion logistic regression on the cue vectors. Measure accuracy against a held-out 10 clips.

That takes a day and tells you whether the cue vocabulary carries the signal at all. If cue vectors predict emotion at ≥ 60%, the whole representation is validated and everything else is engineering. If they do not, the vocabulary is wrong and you fix it before labelling 500 clips.

**This is the cheapest possible de-risking step in the entire project. Do it first.**

## 8.10 What success looks like

A 12-second shot in which:

- a viewer can name the emotion without being told,
- a viewer can describe *what changed* between the first and last beat,
- a viewer, asked whether the character is hiding something, says yes when the label says suppressed,
- and nobody says "the face is doing something weird".

That is a higher bar than any public anime generator currently clears in a controlled test, and it is achievable with the architecture in this project.

---

## Development test workflow — state at 2026-12-26

**Working state.** **Nothing in this document is implemented.** There is no
emotion representation, performance-curve model, cue encoder, emotion critic
or preference head in `engine/`; no annotated clip exists; no training can run
on this machine (Windows Smart App Control, no admin). The only place
"emotion-first" affects working code is curatorial: content is limited to
emotional-drama prompts and the scene/edit tools assume quiet camera motion
and dips between unrelated shots. The generic substrate this model would
eventually drive is real: semantic plates with nearness, per-pixel depth,
camera presets, timeline mixing and the QC metrics.

**What verifies this document.**

- Nothing directly — no test group covers emotion labels, curves, critic
  ranking or the twelve primaries. A passing 176-case matrix is not evidence
  for any claim in this file.
- Indirectly, the substrate tests that would have to hold first do pass:
  `semantic`, `plates`, `camera`, `parallax`, `atmosphere`, `scene`, `qc`
  and the QC-gated real shots in `real-pipeline`.
- This section must be replaced with measured results only when a critic or
  curve model exists and gets its own test group.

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
