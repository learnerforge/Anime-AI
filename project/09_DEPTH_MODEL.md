# 09 — The Anime Depth Model (`TOON-DEPTH`)

This is the one model the project trains from scratch that genuinely does not exist in adequate form, that fits on 6 GB, and that unlocks everything downstream: parallax, layer separation, fog, occlusion, and the 2.5D warp that replaces per-frame diffusion.

**Scope of this document:** dataset construction, architecture, losses, training recipe, evaluation, deployment, and what to do when it fails.

---

## 9.1 Why public depth models fail on anime

| Failure | What it looks like | Why |
|---|---|---|
| Flatness | a whole character gets one depth value | models are trained on photos; cel-shaded regions have no texture gradient to infer depth from |
| Background absorption | character merges into the background plate | no notion of "painted plate behind a cutout" |
| Line confusion | lines become ridges or holes | edge priors from photos treat dark lines as shadow boundaries |
| Atmospheric misread | distant mountains read as close-but-blurry | models conflate blur with defocus, not aerial perspective |
| Temporal crawl | depth flickers between frames | frame-independent inference |
| Compositional cheating | forced perspective, mismatched vanishing points | anime does not obey physical geometry |

Some of this improves with anime-tuned models (See-through ships an anime-finetuned Marigold depth, Apache-2.0). None of them encode **layer structure**, which is the thing we actually need: "this character plate is in front of that background plate, and the gap is 1.8 m".

## 9.2 What the model must output

For a keyframe or a short clip:

1. **Relative depth map** `D ∈ [0,1]`, higher = farther, temporally stable across 4–8 frames.
2. **Layer ordinal field** — a soft assignment to depth bands, so that a character can be lifted as a plate.
3. **Edge-aligned confidence** — low confidence at disocclusion edges, so the compositor knows where not to trust it.

Not metric depth. Metric depth is unverifiable in animation (a character's "distance" is a drawing decision) and unnecessary: parallax needs *ratios*, fog needs *relative* distance, and layer ordering needs *ordinality*. Choosing relative depth is a significant simplification and it is the right one.

## 9.3 Where ground truth comes from (the key idea)

You cannot label anime depth by hand at scale. You can *manufacture* it.

### Source A — Synthetic 2.5D renders (exact GT)

```
layers (RGBA) + per-layer depth + camera path
        │  your renderer (Blender or a numpy compositor)
        ▼
frame.png  +  depth16.png  +  layer_mask_i.png  +  camera.json
```

Because the scene is authored, depth is **exact**, including:
- occlusion order (by construction),
- parallax consistency across a camera move (render 4–8 frames of a slow pan),
- line art with a toon shader,
- atmosphere *without* fog (train on clean renders; fog is applied later, analytically).

Target: **2,000–4,000 synthetic shots × 6–12 frames = 15k–45k frames.** At ~2 s/frame of CPU rendering (EEVEE or a numpy compositor at 640×360), that is 8–25 hours of rendering, parallelisable across 20 threads.

Style transfer (optional, low denoise img2img with a small anime model) must be applied **before** pairing, and depth kept from the clean render. Verify by re-projecting: if the stylised image's edges no longer align with the depth edges, discard or re-render.

### Source B — Real anime keyframes with pseudo-depth (teacher distillation)

Run an anime-tuned depth teacher (See-through's Marigold checkpoint, or Depth Anything V2 + VDA) on real keyframes. Keep only labels that pass:

- horizontal-flip consistency: `|D(x) - flip(D(flip(x)))| < τ`
- multi-scale consistency: 512 vs 640 agreement after scale-shift alignment
- layer agreement: the character mask interior has lower depth variance than the background
- no "flat depth" degeneracy: `std(D) > 0.02`

Expect 40–60% of frames to pass. At 60k candidate keyframes, that is 25k–35k usable frames.

### Source C — Real keyframes with ordinal supervision only

Run layer decomposition (See-through, quantised to 8 GB, or your own segmentation + manual ordering on 200 frames) on a few thousand keyframes. You do not get depth values, only **ordering**: character < midground < background. That is enough for an ordinal loss and it is cheap.

This is the highest-value-per-label data in the project: ordering is what the downstream compositor actually needs.

### Mix

| Source | Frames | Weight | Purpose |
|---|---|---|---|
| A synthetic | 30k | 0.55 | exact geometry, parallax, edges |
| B real pseudo | 25k | 0.30 | real line art, real composition, style |
| C ordinal | 5k | 0.15 | layer order on real footage |

## 9.4 Architecture (chosen for 6 GB, not for glory)

```
input: 4 frames, 512×288, RGB
  │
  ├─ DINOv2 ViT-S/14 backbone (FROZEN, 21M)
  │     tokens: 37×21 = 777 per frame, 4 frames = 3,108
  │
  ├─ temporal attention blocks × 4 (trainable, 3.2M)
  │     interleaved: spatial attn within frame, temporal attn across frames
  │
  ├─ DPT-style decoder (trainable, 9.5M)
  │     reassemble 4 scales → 1/4 → 1/2 → 1/1
  │
  ├─ heads:
  │     depth        (1 ch, sigmoid, relative)
  │     ordinal      (4 ch, softmax over depth bands)
  │     confidence   (1 ch, sigmoid)
  │
  └─ line branch: 3×3 conv stack on early features → edge weight map (trainable, 0.4M)
```

**Trainable parameters: ~13–16 M.** Frozen backbone means no optimizer state for 21 M params, which is what makes batch 4 × 4 frames fit.

```
weights:      DINOv2-S 42 MB (frozen, fp16) + decoder/heads 60 MB fp32
activations:  4 frames × (777 tokens × 384 d) per layer, grad-ckpt on decoder
optimizer:    16M × 12 B ≈ 190 MB
peak VRAM:    ≈ 4.2–5.4 GB at bs=4 clips (16 frames total)
fallback:     bs=2 clips (8 frames) → ~3.2 GB
```

If it OOMs at bs=4, drop to 2 and raise gradient accumulation to 2. Same effective batch.

## 9.5 Losses

```
L = 1.0 L_ssi        scale-shift-invariant depth L1
  + 0.5 L_grad        depth gradient L1 (∂x, ∂y)
  + 0.4 L_ord         ordinal/layer ranking hinge
  + 0.3 L_temporal    flow-warped temporal consistency
  + 0.2 L_line        edge-weighted depth (weight at line pixels)
  + 0.1 L_conf        confidence calibration (BCE on disagreement with teacher)
```

**L_ssi** — standard scale-and-shift invariant loss; lets relative depth be compared regardless of arbitrary global scale:

```
d* = (d̂ - mean(d̂)) / std(d̂) · std(d) + mean(d)
L_ssi = mean(|d* - d|)
```

**L_grad** — penalises flat regions and depth cliffs in the wrong place:

```
L_grad = mean(|∇d̂ - ∇d|)
```

**L_ord** — the layer loss, and the reason this model exists. For pixel pairs `(i, j)` known to be in different layers with `layer(i) < layer(j)` (nearer):

```
L_ord = mean( max(0, d̂_i - d̂_j + m) )        m = 0.05
```

Sample 2,000 pairs per batch, weighted toward pairs that straddle a character boundary. Without this term the model collapses to smooth-blob depth and parallax looks like a warped photograph.

**L_temporal** — warp depth at `t+1` back to `t` using optical flow (RAFT-small or DIS) and penalise mismatch. This is what removes the crawl:

```
L_temporal = mean( |warp(d̂_{t+1}, F_{t→t+1}) - d̂_t| )
```

**L_line** — weight the depth loss by line presence, so depth edges align with drawn lines rather than smearing across them:

```
w = 1 + 4 · line_mask
L_line = mean(w · |d̂ - d|) / mean(w)
```

## 9.6 Training recipe (this machine)

```yaml
# configs/depth/toon_depth_v1.yaml
model:
  backbone: dinov2_vits14        # frozen
  input: [512, 288]
  clip_len: 4
  temporal_blocks: 4
  ordinal_bands: 4

data:
  synthetic: {root: data/synth/depth, weight: 0.55}
  real_pseudo: {root: data/real/pseudo_depth, weight: 0.30}
  real_ordinal: {root: data/real/order_only, weight: 0.15}
  aug: [hflip, color_jitter, crop_640x360, small_rotation_2deg]

optim:
  optimizer: adamw
  lr: 2.0e-4            # cosine, 500 warmup
  weight_decay: 0.01
  batch_clips: 4
  grad_accum: 1
  precision: bf16
  grad_checkpoint: true
  epochs: 12            # ~40k steps at 3.4k clips
  ema: 0.999

val:
  every: 1000 steps
  metrics: [delta1, ordinal_acc, temporal_warp, edge_f1]
```

### Wall-clock estimate

| Phase | Steps | Time (est.) |
|---|---|---|
| Smoke test (overfit 8 clips) | 200 | 10 min |
| Main run | 40k | 7–12 h |
| Ablation: no L_ord | 20k | 4–6 h |
| Ablation: no L_temporal | 20k | 4–6 h |
| Finetune on real pseudo only | 5k | 1–2 h |

Run overnight with `.done` markers and checkpoint every 500 steps. Expect thermal throttling; budget 12 h.

### Two rules that prevent wasted weeks

1. **Overfit 8 clips to near-zero loss before any real training.** If you cannot overfit, the bug is in the pipeline or the loss, not the data.
2. **Freeze the backbone.** Unfreezing DINOv2 on 6 GB is how you spend three days debugging OOM instead of training. The backbone's features are already good; the decoder and temporal blocks are where anime-specific structure lives.

## 9.7 Evaluation

Metrics, in priority order. The first one is the only one that decides ship/no-ship.

| Metric | Definition | Target |
|---|---|---|
| **Ordinal accuracy** (primary) | over 500 human-verified layer pairs, does the model order them correctly? | ≥ 0.90 |
| **Parallax plausibility** | render a 40 px pan; do layer edges move consistently with depth? human A/B | ≥ 70% prefer over teacher |
| **Edge alignment** | fraction of strong lines with a depth discontinuity within 2 px | ≥ 0.60 |
| **Temporal warp error** | flow-warped L1 between consecutive frames | < 0.02 |
| **δ1 (synthetic only)** | fraction of pixels within 1.25× GT | ≥ 0.85 |
| **Speed** | ms/frame at 640×360 on the 3050 | < 120 ms |

**The human A/B is not optional.** Ordinal accuracy can be gamed by a model that always says "character in front" — which is usually true and useless when the camera reveals a doorway behind a shoulder. Test on shots where the ordering is *not* obvious.

### Test set

100 keyframes from 10 shows, none in training, each with:
- 5–10 human-verified layer pairs
- 1 short camera move (or a synthetic-parallax rendering)
- a human preference label vs the teacher

Build this set **before** training. If you build it after, you will unconsciously pick frames your model likes.

## 9.8 Deployment

```python
# runtime API
depth = ToonDepth.load("models/toon_depth_v1.safetensors")
out = depth.infer(frames, size=(640, 360), clip=4)   # → depth [T,H,W], conf [T,H,W]
```

Export to ONNX fp16 and validate against the PyTorch output (`max_abs_diff < 1e-3`). ONNX gives ~2× speed on this GPU for pure inference and avoids loading the training stack into the production process.

In the production loop, depth is called:
- once per **key layer** (not per frame) for flat plates,
- once per 4-frame chunk for deforming layers (hair, cloth),
- and cached by layer hash, because keys are reused across frames.

## 9.9 How depth feeds everything else

| Consumer | Uses |
|---|---|
| 2.5D warp | parallax offset per pixel: `Δx = f·T_x / d` |
| Layer extraction | ordinal bands → plate separation |
| Fog/haze | `T(d) = exp(−βd)` transmission |
| Depth of field | blur radius ∝ `|d − focus|` |
| Occlusion | nearer layer drawn over farther; disocclusion flagged by `conf` |
| Motion | nearer layers move more (automatic parallax) |
| Evaluation | depth consistency as a flicker metric |

That is why this model is the keystone: one small network makes six other subsystems possible, and every one of them is a compositing operation rather than a generative gamble.

## 9.10 If it fails

Failure is plausible. Plan the fallback now so the project does not stall.

| Failure | Signal | Fallback |
|---|---|---|
| Ordinal accuracy < 0.75 after 40k steps | model ignores L_ord | add explicit layer masks as input (2-channel: character mask, bg mask) |
| Depth flickers | temporal loss too weak | increase L_temporal weight, add 8-frame clips at lower res |
| Works on synthetic, fails on real | domain gap | finetune on real pseudo labels, add style aug |
| Too slow at inference | > 200 ms/frame | distil to ViT-T/14, or run at 384×216 and upsample |
| Cannot beat teacher | — | ship the teacher + our ordinal head as a hybrid; still useful |

**Kill criterion (from `03_PROBLEMS.md`):** if after two full training attempts the model cannot beat Depth Anything V2 / See-through depth on the 100-frame human A/B, stop training it, keep the ordinal head, and use the teacher at inference. The project continues; it just loses the "own model" claim for depth. That is an acceptable outcome and must be decided by the metric, not by attachment.

## 9.11 The research contribution, stated honestly

> A small, temporal, anime-specific relative-depth model trained on a mixture of synthetic 2.5D renders with exact geometry, distilled pseudo-labels from an anime-tuned diffusion depth teacher, and ordinal layer supervision — evaluated on layer ordering and parallax plausibility rather than photometric depth error.

That is a legitimate, publishable, buildable contribution on a laptop. It is also the piece that makes the whole 2.5D architecture work. Nothing else in this project has a better ratio of novelty to feasibility.

---

## Development test workflow — state at 2026-12-26

**Working state.** The custom **TOON-DEPTH model is not trained**; no part of
the synthetic-GT, distillation or ordinal-supervision recipe in this document
has been run. The runtime uses the borrowed **Depth Anything V2 Small** fp16
ONNX graph (`E:\am\models\depth-anything-v2-small\onnx\model_fp16.onnx`,
47.3 MB) on DirectML: 0.34–0.66 s warm, input height/width rounded to a
multiple of 14 (882×518 for a 768×448 key), inverse depth bounded 0..1 with
`z = 1 - disp`, and on the rooftop key 23.4 % of pixels are ReLU-clamped to
zero. That sparsity is why the semantic layer (`semantic.py`) blends measured
nearness with class priors rather than trusting depth everywhere.

**What verifies this document.**

- `real-models`: Depth Anything returns a bounded, finite inverse-depth map of
  the key's size, `z == 1 - disp`, input dimensions divisible by 14 and
  preserving the key's aspect; repeated inference is deterministic (max diff
  0.0).
- `semantic` (17 cases): `informative` treats only disp > 1e-6 as measured;
  `far_span` falls back to 0.12 with fewer than 64 measured pixels and caps at
  its ceiling; `nearness_of` blends measured depth and class prior by
  confidence; unmeasured far regions cannot leapfrog measured ones.
- `plates` (14 cases): backplate carries the per-pixel depth field; plates are
  ordered by nearness; drop-below filtering; subject nearest.
- `real-pipeline`: rooftop builds five plates with subject nearest and passes
  QC; the depth-band fallback on the road key yields four bands
  `[back, mid1, mid2, near]` and passes QC.
- Not covered: anything requiring ground-truth depth (the trained model, its
  losses and metrics do not exist).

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
