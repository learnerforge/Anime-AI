# 13 — The Director

The director is the module that turns *intent* into a shot list, a performance, and a decision about whether the result is good enough. It is the difference between a generator and a production system.

It is also, deliberately, **mostly rules and an LLM** — not a trained model. That is the right call for a one-person project: rules are debuggable, and an LLM with a constrained schema is a perfectly good planner.

## 13.1 The hierarchy of intent

```
story          "a girl learns her friend knew and said nothing"
 └ act         "the discovery"
    └ sequence "after class, the classroom empties"
       └ scene "the confrontation at the window"
          └ beat   "she realises"  ← the atom of emotion
             └ shot  "MS push-in, 6.2 s, silent"
                └ performance curve + camera + audio
```

Everything below a beat is mechanical. Everything above a shot is planning. The director's job is the middle: **beats → shots**, and **shots → verdicts**.

## 13.2 Beat sheet format

```json
{
  "scene_id": "sc_0007_003",
  "title": "The window",
  "place": "classroom_afternoon",
  "characters": ["chr_aoi", "chr_ken"],
  "duration_target_s": 42,
  "beats": [
    {"id": "b1", "kind": "establish", "emotion": "calm", "intensity": 0.3,
     "function": "place the space, show the silence", "duration_s": 5},
    {"id": "b2", "kind": "dialogue", "speaker": "chr_ken", "emotion": "guilt",
     "intensity": 0.45, "suppression": 0.5,
     "line": "You already knew, didn't you.", "duration_s": 6},
    {"id": "b3", "kind": "reaction", "emotion": "hurt", "intensity": 0.75,
     "suppression": 0.8, "function": "she does not answer", "duration_s": 8},
    {"id": "b4", "kind": "hold", "duration_s": 2.5,
     "function": "let it land; no music", "camera": "static"},
    {"id": "b5", "kind": "decision", "emotion": "determination",
     "intensity": 0.35, "function": "she chooses to leave", "duration_s": 6},
    {"id": "b6", "kind": "aftermath", "emotion": "grief", "intensity": 0.5,
     "function": "empty room, her chair", "duration_s": 6}
  ]
}
```

A beat has an emotion, an intensity, a function, and a duration. Nothing else. Everything visual is decided later, which is what allows the director to change its mind cheaply.

## 13.3 Shot grammar (the rules that make it read as anime)

These are defaults, not laws. They exist so the planner has good instincts.

### Beat kind → shot pattern

| Beat | Default pattern | Duration |
|---|---|---|
| `establish` | WS static (or slow pan) → insert detail | 4–7 s |
| `dialogue` | MS over-the-shoulder → CU on the listener | 4–8 s |
| `reaction` | insert (hands/object) → body → CU face | 6–10 s |
| `hold` | CU or MCU, static, no cuts | 1.5–3 s |
| `decision` | CU → pull-back to MS as they move | 5–7 s |
| `reversal` | hold on the face 1 beat too long, then cut | 3–5 s |
| `aftermath` | WS empty space, character absent or small | 4–8 s |
| `intimacy` | MCU, shallow DoF, slow push-in | 6–12 s |
| `isolation` | wide, subject off-centre, negative space | 5–8 s |

### Emotion → camera rules

| Emotion | Camera | Why |
|---|---|---|
| suppression | static, slightly wide, hold | the audience leans in |
| grief | slow push-in, or static and let it sit | never cut away early |
| anger (low) | static, frontal, symmetrical | pressure |
| anger (high) | handheld micro-shake, closer | loss of control |
| fear | pull back or hold wide | isolation |
| joy | slight push-in, warmer grade | invitation |
| embarrassment | cut away to insert, then back | the character wants to hide |
| determination | low angle, slow push, no cut | resolve |

### Cut rules

1. Cut on movement (2–4 frames into the action) when you want energy.
2. Cut on stillness only after ≥ 1.5 s of hold, and only when the stillness has been "read".
3. Never cut in the first 6 frames of an emotion onset — the audience has not registered it.
4. Insert → body → face for reactions; the insert buys time and hides the face generation.
5. J-cut: next scene's audio starts 0.3–0.8 s before the picture. Cheapest way to make editing feel professional.
6. Match on action across a cut (a hand reaching, a head turning), not on static frames.

### The three-beat rule

Any emotional turn needs at least three shots: **setup** (before), **event** (the thing), **reaction** (after). Two is a jump; four is indulgence. Most amateur AI films cut straight from setup to reaction and feel hollow.

## 13.4 Shot list DSL

```json
{
  "shot_id": "sh_0032",
  "beat_id": "b3",
  "duration_s": 6.2,
  "scale": "medium_close",
  "angle": "eye_level",
  "camera": {"move": "push_in", "from_zoom": 1.00, "to_zoom": 1.12,
             "easing": "ease_in_out", "max_disocclusion": 0.08},
  "characters": [{"id": "chr_aoi", "screen": "center", "facing": "3q_left"}],
  "layers": ["fg_desk", "char_aoi", "mid", "bg_windows", "sky"],
  "performance": {"emotion": "hurt", "intensity": 0.75, "suppression": 0.8,
                  "from": "calm", "onset_s": 1.4, "hold_s": 4.2,
                  "release_s": 0.6, "leakage": ["blink_hold", "swallow"]},
  "audio": {"music": "none", "ambience": "room_tone", "sfx": ["clock_tick"],
            "dialogue": null},
  "atmosphere": {"fog": 0.02, "dust": 0.25, "bloom": 0.2},
  "look": "warm_dusk_v2",
  "constraints": ["no_cut", "no_mouth_open", "hands_off_screen"]
}
```

`constraints` is the most useful field in the whole system: it encodes what the pipeline is bad at, so the director avoids it *by design* rather than discovering it after three failed retakes.

## 13.5 The planner prompt

System prompt (abbreviated; the full version lives in `configs/prompts/director_system.md`):

```
You are a storyboard director for a 2D anime drama. You do not write prose.
You output JSON that matches the ShotList schema exactly.

Rules:
- Every beat must be covered by 1-3 shots. Never 4+ for a single beat.
- An emotional change needs setup, event and reaction shots.
- Prefer stillness over movement. Prefer a hold over a cut.
- Never put two characters in one shot unless they are in different
  screen halves and the shot is a medium or wider.
- Avoid hands, teeth and profile faces unless the beat requires them.
- If an emotion is suppressed, include at least one leakage cue.
- Every shot must have a camera move from the allowed list.
- Durations: reaction 4-8s, hold 1.5-3s, dialogue 3-7s.
- Output only JSON.
```

The planner is a **local** model (Qwen3-4B/8B, Q4) for privacy, cost and latency, with a JSON schema validator and 3 repair attempts. If it still fails, fall back to the hand-authored default shot list for that beat kind. The system must never block because an LLM hallucinated a field.

## 13.6 The critique loop

```
for attempt in 1..3:
    shot = render(spec)
    report = critique(shot, spec)
    if report.passed: return shot
    spec = repair(spec, report)     # targeted, single-variable change
raise RetakeExhausted(shot, report)
```

`critique` returns structured findings, not a score alone:

```json
{
  "passed": false,
  "checks": {
    "identity":     {"ok": false, "min_cosine": 0.71, "at_key": 4},
    "flicker":      {"ok": true,  "warp_err": 0.011},
    "emotion":      {"ok": true,  "pred": "hurt", "top2": ["hurt","sadness"]},
    "readability":  {"ok": true,  "human_later": true},
    "sync":         {"ok": true,  "offset_ms": 40},
    "composition":  {"ok": true,  "subject_center_offset": 0.06}
  },
  "diagnosis": "identity drift on keys 4-6 (3/4 turn)",
  "actions": [
    {"op": "set", "path": "generation.lora_weight", "value": 0.95},
    {"op": "set", "path": "generation.ip_adapter_strength", "value": 0.7},
    {"op": "replace", "path": "characters[0].facing", "value": "3q_right"}
  ]
}
```

The `actions` are the important part. A retake loop that says "try again" is a slot machine; one that says "identity dropped on the 3/4 turn, raise reference strength" is engineering.

## 13.7 Continuity checking

Before a shot is accepted, diff it against `continuity_state` (`07_ANNOTATION_SCHEMA.md` §7.12):

| Check | Method |
|---|---|
| Place matches | environment embedding vs the scene's plate |
| Time of day matches | estimated light colour temperature vs the scene |
| Wardrobe matches | outfit tag + palette of the character region |
| Weather matches | rain/snow presence detection |
| Props present | detector for the prop, or its holder |
| Injuries consistent | region check against the state |
| Knowledge consistency | LLM check of the dialogue against `knowledge` map |

The knowledge check is cheap and catches the error that would otherwise require re-rendering three shots: a character referencing something they have not learned yet.

## 13.8 Pacing

A 30-minute film is not 30 minutes of the same density.

| Phase | Shot length | Cuts/min | Music |
|---|---|---|---|
| Opening / establish | 8–12 s | 6–8 | sparse, ambient |
| Development | 5–8 s | 10–14 | thematic, low |
| Turn / crisis | 3–6 s | 16–22 | rising, or absent |
| Climax (emotional) | 6–12 s (longer, not shorter) | 6–8 | peak then dropout |
| Aftermath | 8–15 s | 4–6 | single instrument or silence |

Note the counter-intuitive rule: **emotional climaxes get longer shots, not shorter.** Action climaxes shorten; emotional ones hold. This is where most AI films fail, because the model is trained to make things happen.

## 13.9 Worked example: "The window" (42 s, 6 shots)

| # | Beat | Shot | Duration | Camera | Audio |
|---|---|---|---|---|---|
| 1 | b1 establish | WS classroom, empty chairs, dust in light | 5.0 | static, slight parallax | room tone, clock |
| 2 | b2 dialogue | MS Ken at the window, over-shoulder on Aoi's back | 6.5 | slow push | his line, no music |
| 3 | b3 reaction | insert: Aoi's hand on the desk, still | 2.2 | static | silence |
| 4 | b3 reaction | CU Aoi, 3/4, gaze down, blink held | 4.8 | static | silence |
| 5 | b4 hold | same CU, no movement, breath only | 2.4 | static | room tone only |
| 6 | b5/b6 | WS from behind: she walks out; he stays | 9.0 | static, she shrinks | footsteps, door, music enters at 6.0 |

Total 29.9 s of picture + planned air = ~42 s with the scene's opening and closing beats. Note: **two shots are silent, one is a hold with no cut, and the camera moves twice.** That restraint is the entire emotional effect, and it is all authored in the beat sheet — not discovered in generation.

## 13.10 What the director must refuse

- A shot with more than 3 characters.
- A profile face when the identity gate is unproven for profiles.
- A cut during an emotion onset.
- A camera move exposing more than 10% new area.
- Dialogue longer than 12 s in one shot (split it).
- A music swell over the emotional peak (drop out instead).
- A "sad scene" scored with sad music and a crying face. That is a caricature. Restraint is the instruction.

## 13.11 Implementation order

1. Hand-author 6 shot lists for one scene. This is your ground truth for what "good" looks like.
2. Implement the schema validator and the renderer. No LLM yet.
3. Implement `critique` with 3 checks: identity, flicker, sync.
4. Add the planner with a 3-shot limit and strict JSON.
5. Add the repair loop with the 6 most common diagnoses.
6. Only then expand to a full scene.

The planner is the last thing you build, not the first. A system with a hand-authored shot list and a working critic is already more capable than a prompt box with a video model.

---

## Development test workflow — state at 2026-12-26

**Working state.** No beat-sheet parser, shot-grammar selector, critique
model, diagnosed-retake loop or emotion-to-camera rule engine exists in
`engine/`. The implemented directorial primitives are mechanical and live in
`anime_mind/scene.py` + `render.py`:

- a scene edit list of shots, each with `image`, `seconds`, `camera`, `amp`
  and an optional transition *into* it: `{"kind": "cut"}`, `{"kind": "dip",
  "seconds": s}` (half fade-out on the previous shot, half fade-in on the
  next, no overlap) or `{"kind": "dissolve", "seconds": s}` (overlapping
  crossfade that pulls the next start earlier); a bare positive number means
  dissolve, zero/negative means cut;
- layout validation: dissolve must be shorter than the incoming shot, dip half
  must fit the outgoing shot; shots must share delivery size; empty scene
  rejected;
- mix weights plus dip background form a convex combination at every sampled
  time; default dip colour is near-black warm `(0.045, 0.032, 0.04)`;
- seven camera presets (`dolly`, `push`, `drift`, `tilt`, `pan_right`,
  `pan_left`, `still`) all starting at rest; `--qc` gates each built shot.

The 19.5 s four-shot example (pan_right → dip → drift → cut → push → dip →
tilt) rendered and passed QC. Authoring the edit list is still a human act;
the director as described in this document is a plan.

**What verifies this document.**

- `scene` (14): transition parsing for cut/dissolve/dip/bare numbers/case
  insensitivity, unknown kind rejected, empty layout rejected, cuts end to
  end, dip half/half no overlap, dissolve overlap shortens timeline, dissolve
  ≥ shot rejected (1.5 s fits in 2 s, 2.0 s and 2.5 s rejected), dip half >
  shot rejected, mixed timeline hand calculation (starts `[0, 3.0, 5.2, 8.2]`,
  total 10.2 s), cut one-hot mix, dip full background at join midpoint,
  dissolve 50/50 at midpoint, convex-combination sweep, `DEFAULT_DIP`.
- `render` (10): `render_scene` writes MP4 + metrics, per-shot stats, cut and
  dissolve timelines, mismatched size rejected; `render_shot` timing stats;
  `encode_frames` and twos; `compose_frame` determinism and zero-camera
  identity.
- `real-pipeline`: the real shots used by the example scene pass `--qc`.
- Not covered: beat sheets, shot grammar, retake critique, emotion rules.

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
