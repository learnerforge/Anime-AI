# 11 — Character System

Identity is the most visible failure mode in AI anime and the least forgiving. A viewer will forgive soft lines and simple backgrounds; they will not forgive the protagonist's face changing between shots.

This document defines a character as a **production asset**, not a prompt.

## 11.1 A character is eight artefacts

```
character/
├── card.json              # canonical description, palette, palette-locked tokens
├── refs/front.png          # clean, neutral, neutral lighting
├── refs/three_quarter.png
├── refs/profile.png
├── refs/back.png
├── refs/expressions/       # 8–12 expression bases (see §11.6)
├── lora/character_v3.safetensors
├── layers/sheet.psd        # decomposed parts (hair, face, eyes, mouth, body, cloth)
├── proxy/proxy.blend       # low-poly 3D proxy for angle consistency
└── embedding.npy           # identity embedding for the gate
```

If any of these is missing, the character is not ready for production. No exceptions, no "we'll fix it in post".

## 11.2 Character card

```json
{
  "character_id": "chr_aoi",
  "name": "Aoi",
  "age_band": "teen",
  "sex": "f",
  "height_cm": 158,
  "build": "slim",
  "skin": "#f6e0d2",
  "hair": {"color": "#2b2b33", "style": "bob", "length": "chin", "fringe": "straight"},
  "eyes": {"color": "#5b7f9e", "shape": "almond", "lashes": "defined"},
  "uniform": {"top": "navy blazer", "tie": "red ribbon", "skirt": "plaid navy"},
  "distinguishing": ["small scar left brow"],
  "trigger": "aoi_mind_char",
  "voice_id": "voice_aoi_v2",
  "palette": ["#2b2b33", "#5b7f9e", "#f6e0d2", "#1e2a44", "#b8323c"],
  "personality": ["reserved", "observant", "dutiful"],
  "physical_notes": "hands often in pockets; posture slightly closed",
  "licence": "commissioned_2026_11",
  "tier": "A"
}
```

The `trigger` is a unique token embedded in every prompt. It is the cheapest identity anchor and it never drifts.

The `palette` is enforced at the compositing stage by a palette-lock pass (quantise the character layer's dominant colours toward the card palette by a small amount). This fixes the "same character, slightly different hair colour" problem that LoRAs alone do not solve.

## 11.3 Building a character (order matters)

```
1. Brief + silhouette sketch        (human, 20 min)
2. Sheet generation                 (SDXL + anime checkpoint, 30 min)
3. Human cleanup of the sheet       (60–120 min — this is the expensive part)
4. Expression bank                  (8–12 variants, 30 min)
5. LoRA training                    (35–60 min GPU)
6. Identity gate validation         (15 min)
7. Layer decomposition              (10 min/sheet, See-through)
8. 3D proxy                         (20 min)
9. Rig + expression wiring          (60 min)
10. Register in world_model         (5 min)
```

Total: **4–6 hours per principal character**, mostly human. Four principals = ~20 hours. That is the cost of consistency, and it is non-negotiable.

**Why human cleanup matters:** the LoRA learns whatever the sheet contains, including the generation errors. If the sheet has an inconsistent fringe, the LoRA will reproduce the inconsistency *as identity*. Clean first, train second.

## 11.4 LoRA training on 6 GB

```yaml
# SD1.5 path (fast, cheap, native 512) - preferred for iteration
base: anything-v5 | aom3 | <anime sd1.5>
resolution: 512
network_dim: 32
network_alpha: 16
batch: 1
grad_checkpoint: true
optimizer: AdamW8bit
lr_unet: 1e-4
lr_te: 5e-5
steps: 1200-1800
images: 40-80 curated (sheet + expression variants + 3/4 + profile)
caption: "aoi_mind_char, <neutral structural caption, no emotion words>"
```

```yaml
# SDXL path (better quality, slower) - for hero shots
base: illustrious-xl-v2 | wai-illustrious
resolution: 640
network_dim: 16
batch: 1
grad_checkpoint: true
optimizer: AdamW8bit
block_swap: true
lr_unet: 8e-5
steps: 900-1400
```

Two rules that matter more than hyperparameters:

1. **Caption structure, not emotion.** Describe what is visible ("navy blazer, red ribbon, chin-length bob"). Never caption "sad" or "happy" — you will bake the emotion into the identity.
2. **Include profile and 3/4 views in the training set.** Otherwise the LoRA only knows the front and collapses the moment the camera turns, which is exactly when you need it.

## 11.5 The identity gate

Every generated keyframe passes through a gate before it is used. No gate, no shot.

```
1. Detect face (anime face detector, HRNetV2 28 landmarks)
2. Align + crop to 256²
3. Embed (DINOv2-S or a small ArcFace trained on our identity set)
4. Compare with character reference embedding (cosine)
5. Geometric check: eye distance / face height ratio within ±8% of reference
6. Palette check: dominant hair/eye cluster within ΔE < 8
7. Reject if any check fails
```

| Check | Threshold | Notes |
|---|---|---|
| Cosine similarity | ≥ 0.75 | calibrate per character; different characters have different separability |
| Eye-spacing ratio | ±8% | catches "same face, wrong proportions" |
| Hair colour ΔE | < 8 | catches drift |
| Face scale | 0.15–0.75 of frame height | reject tiny/huge faces for detail reasons |

When a keyframe is rejected, the retake is **specific**: "identity 0.71, raise LoRA weight to 0.95 and reference strength to 0.7, regenerate". Diagnosis, not dice.

## 11.6 The expression bank (the most important trick)

Generating expressions from text per shot is unstable. Generating them **once per character** and reusing them as layers is stable, cheap and controllable.

For each character, produce 10–14 bases:

```
neutral, smile_small, smile_big, laugh, sad, grief, cry, anger_low, anger_high,
fear, surprise, embarrassment, longing, determination
```

Then:

- decomposed into eye / brow / mouth / blush sub-layers,
- aligned to the same head pose and canvas,
- blended at runtime with weight curves from the performance model.

This gives you **expression interpolation without diffusion**: the mouth opens along a curve, the brows move 3 px, the blush fades in. It is exactly how 2D animation rigs work, and it eliminates facial boil entirely.

When a shot needs an expression outside the bank (rare), generate that one frame with the LoRA, gate it, and **add it to the bank**. The bank grows; instability shrinks.

## 11.7 Multi-character shots

Never put two characters in one diffusion call. You will get identity soup: swapped hair colours, merged clothing, a third face in the background.

Instead:

```
for each character (back to front):
    generate on transparent or plate-matched background
    gate identity
    decompose to layers
    composite with occlusion masks
```

Composition rules:

- Render back-to-front; nearer characters occlude farther ones with a soft 1–2 px edge.
- Share one light direction and one grade across all characters.
- Add contact shadows between characters where they overlap.
- If a character is behind another, do not generate their occluded half — generate the visible part and let the occlusion mask do the rest.

## 11.8 Angles and the 3D proxy

The killer problem: a LoRA trained on front/3-4/profile still fails at 60° with the head tilted. The face "wobbles" between plausible and wrong.

Solution: a **low-poly proxy**, not a beautiful model.

```
Hunyuan3D 2.5 shape-only (6 GB) or TripoSR
  → mesh from the front reference
  → retopo to 2–4k tris (Blender: decimate)
  → rig: head, neck, spine, 2 arms, 2 legs
  → pose the proxy into the required angle
  → render depth + normal + pose skeleton
  → feed those as ControlNet conditions to the diffusion model
```

The proxy does not need to look like the character. It needs to be **geometrically consistent** so that the head turn is plausible and the same from every angle. This is standard practice in 3D-assisted animation and it converts "identity collapses at 60°" into "identity survives at 60°".

Cost: one proxy per principal (20 min) and ~2 min per posed angle. Cheap compared with retakes.

## 11.9 Rigging for 2.5D animation

Two tiers, choose per shot:

| Tier | Method | Use | Cost |
|---|---|---|---|
| **Rigid** | plate transform + affine warp | walking-away shots, back views, small motion | ~0 |
| **Part rig** | head / torso / arms as separate warped meshes | dialogue scenes, gestures | moderate |
| **Proxy render** | 3D proxy posed → depth/pose → diffusion re-render | difficult angles, turns | expensive |

Rule: **use the cheapest tier that passes the gate**. Most emotional shots are rigid or part-rig. Save the proxy for the two or three shots per scene where the camera actually turns.

## 11.10 Wardrobe and state

Continuity requires the character asset to be **stateful**:

```json
{
  "character_id": "chr_aoi",
  "scene_id": "sc_0007_003",
  "outfit": "winter_uniform",
  "outfit_state": {"blazer": "buttoned", "ribbon": "loose", "wet": false},
  "hair_state": {"tied": false, "wind": 0.1},
  "injuries": [],
  "held_props": []
}
```

Outfit variants are separate LoRAs or separate layer sets, not prompt edits. "Winter uniform" is an asset; "wearing a winter uniform" is a wish.

## 11.11 Voice as part of identity

A character is not just visual. Each character card carries a `voice_id` bound to a TTS reference clip (≥ 10 s, clean, emotional-neutral). All dialogue for that character uses that reference. If the voice changes between scenes, the character breaks as badly as if the face changed.

Voice cloning of real people is prohibited (`20_LEGAL_ETHICS.md`). Use synthetic or consented voices.

## 11.12 Character QC checklist

Before a character is marked production-ready:

- [ ] Sheet cleaned by a human; no generation artefacts
- [ ] Four views consistent (front, 3/4, profile, back)
- [ ] 12 expression bases aligned on one canvas
- [ ] LoRA trained and validated on 20 held-out prompts
- [ ] Identity gate: 18/20 held-out generations pass cosine ≥ 0.75
- [ ] Profile view passes the gate (this is the hard one)
- [ ] Palette lock calibrated
- [ ] Layer decomposition clean (no holes inside the silhouette)
- [ ] Proxy rigged and exporting depth/normal/pose
- [ ] Voice reference recorded and bound
- [ ] Registered in `world_model` with licence and tier

Twelve checkboxes. A character that fails three of them is not "almost ready"; it is a source of 200 broken shots.

## 11.13 What good looks like

The test that matters: generate 20 shots of the same character — different angles, distances, lighting, expressions, two of them in profile — put them in a grid, and ask someone who has never seen the character: *"is this the same person?"*

If the answer is a hesitation, the character is not ready.

---

## Development test workflow — state at 2026-12-26

**Working state.** Implemented: the **ISNet-anime matte** (`skytnt/anime-seg`,
`isnetis.onnx`, 167.9 MB, BGR input with RGB mean/std) turns the character into
one rigid nearest plate with soft alpha; the subject RGB is un-premultiplied
against the backplate; the backplate is filled only beneath the solid core
(`matte >= 0.5`); the matte is computed on the **plain** key (`matte_key` from
`prepare_key`), never the Real-ESRGAN/sharpened delivery key. The measured
reason: on the rooftop key ISNet covers 24.05 % of the plain key but 72.78 %
of the sharpened ESRGAN key, which previously caused guard-ring leakage and
QC failure. Identity continuity today is only the `{character}` prompt
placeholder plus a fixed character seed (`anime_mind/identity.py`); it is
**not** identity preservation across poses, angles or expressions.

Not implemented: character card store, expression bank, LoRA training, 3D
proxy rig, the cross-shot identity gate, layer-wise character rigging. No
training can run on this machine (Smart App Control, no admin).

**What verifies this document.**

- `real-pipeline`: ISNet on the plain key gives 24.05 % coverage in the
  15–35 % window and is deterministic; ISNet on the sharpened key leaks to
  72.78 % (> plain + 10 points and > 45 %); rooftop `Shot.build` gives five
  plates `[backplate, building, building+1, floor+1, subject]` with subject
  coverage 24.1 % and QC pass (identity 0.00087, hot 0.00013, flicker
  0.0060/0.0087, exposed fill 0.0048); `--no-matte` and an environment key
  with matte enabled have no subject plate and pass QC.
- `real-models` `prepare_key`: plain key == `matte_key` with upscaling off;
  with upscaling on, `matte_key` equals the plain cover fit while the delivery
  key differs (mean 4.9/255), and supersampled size is 3072×1792.
- `plates`: subject alpha is the soft matte, un-premultiplication reproduces
  the key (max err 6e-8 over 552 fringe pixels), non-subject regions get
  feathered alpha.
- `identity` (5): placeholder expansion, character seed inheritance, explicit
  seed precedence, environment prompts not inheriting the character seed,
  missing description rejected.
- Not covered: LoRA/identity quality, expressions, multi-shot consistency.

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
