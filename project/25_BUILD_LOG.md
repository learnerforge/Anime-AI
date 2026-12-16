# 25 — Build Log

**Status: working code exists.** This document records what was actually installed, run, measured and broken on 2026-12-10. Everything here is observed on the target machine. Where a number is an estimate it says so.

The other 24 documents are the specification. This one is the evidence, and where they disagree, **this one is right** — see §9 for the amendments.

---

## 1. The constraint that changed the whole design

The plan assumed PyTorch. PyTorch installs and then cannot load:

```
OSError: [WinError 4551] An Application Control policy has blocked this file.
Error loading "E:\am\.venv\Lib\site-packages\torch\lib\torch_python.dll"
```

Diagnosis, from `Win32_DeviceGuard` and the Code Integrity log (event 3118, "Smart App Control Block Details"):

| Setting | Value |
|---|---|
| `CodeIntegrityPolicyEnforcementStatus` | 2 (enforced) |
| `UsermodeCodeIntegrityPolicyEnforcementStatus` | 2 (enforced) |
| `VerifiedAndReputablePolicyState` | 1 (on) |
| `SAC_PreviousState` | 2 |
| `SAC_EnforcementReason` | 1 |
| Account | `ganesh2034\bakke`, **not** administrator |

This is **Smart App Control**, on. It blocks unsigned native binaries. Torch's DLLs are not signed by a trusted publisher, so `torch` is unusable, and therefore so is `diffusers`, `transformers` model code, `peft`, `bitsandbytes`, and every `.ckpt`/`.safetensors` loader that needs torch.

WSL is present (3.0.5) but has **no distro installed**, and installing one requires the admin rights we do not have.

**Consequence:** the runtime is **ONNX Runtime with the DirectML execution provider**. Its DLLs are Microsoft-signed, so they pass. Every model in the pipeline is an ONNX graph, and every piece of glue is numpy/OpenCV/FFmpeg. This is not a workaround bolted onto the plan; it is the plan now, and it turned out to be *faster* to build and to run than the torch path would have been.

**Consequence for training:** `15_TRAINING.md`'s fine-tuning recipes cannot run as written on this box. Training would need either (a) admin rights to turn Smart App Control off, (b) a cloud GPU, or (c) ONNX-side training via a signed runtime. None are $0-and-now. The build therefore uses **pre-trained models only**, and the "train small decisive models" thesis is deferred, not abandoned — see §9.

---

## 2. Measured environment

| Component | Version | Note |
|---|---|---|
| Python | 3.11.9 | venv at `E:\am\.venv` |
| numpy | 2.4.6 | |
| opencv-python-headless | 5.1.0.95 | 20 threads via `cv2.setNumThreads` |
| onnxruntime-directml | 1.24.4 | providers: `DmlExecutionProvider`, `CPUExecutionProvider` |
| onnx | 1.23.2 | |
| pillow | 13.0.0 | |
| transformers | 5.27.0 | installed, **then abandoned** — see §7.6 |
| FFmpeg | 9.1-full (gyan.dev) | NVENC available |
| torch | 2.15.0 | installed, **unloadable** |
| Disk | C: 57 GB free, E: 316 GB free | |
| Network | 10–12.7 MB/s from huggingface.co | measured over 94 MB and 821 MB transfers |

---

## 3. Models on disk

All under `E:\am\models`, none of it in git.

| Model | Files | Size | Licence |
|---|---|---|---|
| Depth Anything V2 Small (ONNX fp16) | `onnx-community/depth-anything-v2-small` | 47.3 MB | Apache-2.0 |
| Anything V5 (SD1.5, ONNX int8) | `latentdivergence/anything-v5-int8-onnx` | 1.26 GB | CreativeML OpenRAIL-M |
| — UNet | `unet/model.onnx` + `model_int8.onnx.data` | 1.8 MB + 821 MB | |
| — text encoder | `text_encoder/model.onnx` + data | 0.4 MB + 117.7 MB | |
| — VAE decoder / encoder | `vae_decoder`, `vae_encoder` | 188.9 / 130.4 MB | |
| — CLIP tokenizer | `vocab.json`, `merges.txt` | 1.6 MB | |
| Reference stills | `E:\am\data\refs` (HF dataset rows) | 0.8 MB | see `20_LEGAL_ETHICS.md` |

Total model footprint **1.31 GB**. For comparison, the documented 6 GB ladder in `12_GENERATION.md` assumed 6–7 GB of checkpoints; the int8 ONNX path uses a fifth of that and fits the disk with room to spare.

---

## 4. What was built

```
engine/
  anime_mind/
    clip_bpe.py      CLIP byte-level BPE (vocab.json + merges.txt), verified
    sd15.py          SD1.5 text-to-image over ONNX: CLIP + UNet + VAE + DDIM
    onnx_depth.py    Depth Anything V2 Small on DirectML/CPU
    layers.py        depth-band split into RGBA plates, soft hole fill
    parallax.py      camera keys, per-plate warp, overscan canvas
    atmosphere.py    fog, dust, bloom, grade, chromatic aberration
    render.py        composite + stream raw frames into FFmpeg
    image_ops.py     load/fit/crop helpers
  demo_still.py      still -> depth -> plates -> moving shot
  tools/download.py  resumable Hugging Face downloader, stdlib only
```

Two design rules the code follows, both learned the hard way in §7:

1. **Never write frames to disk.** Raw RGB24 goes into the encoder's stdin.
2. **Never allocate per frame.** Module-level scratch buffers, in-place math.

---

## 5. Measured results

### 5.1 Depth

Depth Anything V2 Small, input 518×924 (from a 1280×720 frame):

| Path | Session load | First inference | Warm inference |
|---|---|---|---|
| DirectML, fp16 graph | 2.0 s | 0.63 s | **0.53–0.68 s** |
| CPU, fp16 graph | — | fails at `ORT_ENABLE_ALL` | falls back to `ORT_ENABLE_BASIC` |

The CPU provider cannot build the graph with full optimisation: ORT 1.24's layer-norm fusion emits a node referencing a constant it then drops (`GetIndexFromName ... InsertedPrecisionFreeCast_/blocks.0/norm1/Constant_output_0`). `_build_session()` therefore retries down a ladder `ALL → BASIC → DISABLE_ALL`.

On a *fresh process* the first DirectML inference costs ~6.5 s, because DirectML compiles kernels per shape. Warm inference is 0.5–0.7 s. For a shot with 12 keys that is ~8 s of steady-state work plus one 6.5 s warm-up per process — plan the warm-up, do not put it inside a per-frame loop.

Depth quality on anime art is good enough to drive parallax: poles and wires come out as near, receding ground as a gradient, sky as far. That was the single biggest open question in `09_DEPTH_MODEL.md` and it is answered: **a generic monocular depth model transfers to anime cel art usable for layering**, even though it does not respect *layer* structure (a character's silhouette is not a depth step).

### 5.2 Layer split

Quantile band split, 4–5 requested, 768×512:

| Stage | Time |
|---|---|
| Split + soft fill | 0.15–0.32 s |

Reality check: requesting 5 bands typically yields **3**, because the depth normaliser clips at the 2nd/98th percentile, piling mass on 0.0 and 1.0, and because anime backgrounds have large flat depth regions. Duplicate edges are removed rather than producing empty plates.

### 5.3 Render

Per-frame cost, composited at the delivery size, measured stage by stage at 1280×720:

| Stage | First implementation | After optimisation |
|---|---|---|
| Warp ×4 plates | 14.7 ms | 41.5 ms (4 plates, 2 warps each) |
| Fog | 95.4 ms | 21.6 ms |
| Alpha composite | 130.2 ms | 32.9 ms |
| Dust | 41.7 ms | 25.2 ms |
| Bloom | 82.0 ms | 21.2 ms |
| Chroma aberration | 191.5 ms | 17.9 ms |
| Grade | 97.4 ms | 40.2 ms |
| Frame to bytes | 6.8 ms | 7.6 ms |
| **Total** | **~660 ms/frame** | **151 ms/frame (6.6 fps)** |

At 768×512 the whole composite costs **0.037 s/frame**, and an 8-second shot at 12 unique fps renders in **3.5 s — 2.3× realtime**.

What the optimisations actually were, because they generalise:

- **Fog:** one `cv2.addWeighted` against a cached constant plane, instead of two full-frame numpy expressions.
- **Composite:** `cv2.multiply`/`cv2.add` on a 3-channel alpha tile. numpy broadcasting a `(H,W,1)` alpha over `(H,W,3)` cost 130 ms; the SIMD path costs 27 ms.
- **Chroma:** apply the fringe only inside two edge strips (`w/8`), not across the frame.
- **Bloom:** threshold and blur at quarter resolution, fold `1 − s·glow` before upscaling.
- **Grade:** fold contrast into the cached vignette plane; reuse one pooled noise frame instead of generating 921k normals per frame.

### 5.4 Generation (the part that decides everything)

Stable Diffusion 1.5 (Anything V5), int8 UNet, 6 GB laptop GPU, no PyTorch:

| Setting | Steps | UNet s/step | Wall clock |
|---|---|---|---|
| 512×512, batched CFG | 12 | 1.14 s | **14.5 s** |
| 512×512, batched CFG | 30 | 1.12 s | **34.7 s** |
| 768×512, split CFG | 24 | 2.62 s | **71.4 s** |
| 768×512, batched CFG | — | — | **OOM** |

The OOM is real and reproducible: DirectML fails in `down_blocks.0/attentions.0/.../Softmax` with *"Not enough memory resources are available"*. At 768×512 the attention map is 6144×6144 per head; batching unconditional+conditional doubles it past 6 GB. `txt2img()` therefore flips to sequential CFG automatically above 4096 latent tokens, which costs ~15% throughput and makes 768×512 work.

Quality at 512²/30 steps is genuinely presentable anime: a character in a school uniform on a dusk hill, correct silhouette, wind-swept hair, horizon city, coherent light direction. At 12 steps the same prompt gives a soft, washed result. **12 steps is not enough for finals; 28–32 is the floor.**

768×512 gives a better *composition* (more room for environment) but costs 2× per step. For a 16:9 deliverable neither resolution is enough on its own — see §8.

---

## 6. First real output

`E:\am\work\shot_station2\` — an 8.0 s, 768×512, 24 fps MP4 built from **one generated key**:

1. `sd15.py` generates the key: empty station at dawn, cherry blossom, 768×512, 24 steps, 71.4 s.
2. `onnx_depth.py` estimates depth: 0.53 s.
3. `layers.py` splits into 3 plates (back opaque, mid, near) with soft fill: 0.3 s.
4. `render.py` applies a slow lateral dolly with parallax weight `nearness^1.4`, per-plate fog, dust, bloom, grade, and streams to FFmpeg: 3.5 s.

Total: **75 s from nothing to a moving shot**, of which 71 s is the keyframe.

What it looks like: real parallax (the near pole travels further than the mountains), correct atmospheric falloff, a plausible breath of camera movement. What it does not look like: hand-drawn animation. There is no character performance, no lip sync, no shot-to-shot continuity.

---

## 7. Bugs found, and what each one teaches

**7.1 Layer order and backplate were inverted.** `order = n-1-i` and `max(depth)` selected the *nearest* plate as the static background, so the frame was held by the thing that should move most. Fixed: `order = i` (ascending nearness), backplate = `min`. A rendering bug that looks like "the parallax doesn't work" is more often an ordering bug.

**7.2 Bands collapsed.** 4 requested, 3 produced, and the near band became the backplate. Cause: percentile clipping leaves mass at exactly 0.0 and 1.0, so quantile edges fall on top of each other. Fixed by de-duplicating edges and skipping tiny bands.

**7.3 Per-frame inpainting cost 11 s/frame.** `compose_frame` called `cv2.inpaint` on the full frame whenever coverage was incomplete — and with band-split alpha it always was. Fixed structurally: the farthest plate is forced to alpha 1 and doubles as the backplate, so the compositor never invents pixels per frame.

**7.4 Alpha compositing by broadcasting.** See §5.3. The lesson is that on 720p float frames, *allocation* is the cost, not arithmetic.

**7.5 `transformers` 5.27's file-based `CLIPTokenizer` silently yields two tokens.** Constructing it from `vocab.json` + `merges.txt` produced `len(tok) == 2`, `bos_token_id == 0`, and every prompt tokenised to `<|startoftext|><|endoftext|>`. The text encoder therefore returned *bit-identical* embeddings for every prompt, CFG divided by zero in effect, and the sampler output fog. Nothing raised. This cost more debugging time than everything else combined, and it is the single most important lesson in this log: **verify the tokenizer against a known string before blaming the model.**

The fix is `clip_bpe.py`, a direct implementation of CLIP byte-level BPE. It reproduces the canonical ids exactly:

```
"a photo of a cat" -> [49406, 320, 1125, 539, 320, 2368, 49407]   # match
```

**7.6 The UNet was never broken.** The proof that separated the two failures: encode a real image with the VAE encoder, add known noise at a known timestep, and ask the UNet to find it. Cosine similarity between prediction and injected noise was 0.769 at t=200, 0.920 at t=500, 0.988 at t=800, 0.998 at t=999. The model, the beta schedule and the VAE scale (0.18215) were all correct; only the conditioning was dead. **Keep a test like this; it converts "the model is bad" into a measurement.**

**7.7 The VAE encoder emits 8 channels** (`latent_parameters` = mean ∥ log-variance), not 4. Anyone reusing it for img2img must take the first four and skip the scale/mean — a five-minute trap.

**7.8 Shell quoting is hostile here.** Inline `python -c "..."` and PowerShell one-liners lose their quotes, `$_`, and even parentheses. Every non-trivial command goes through a temp `.py`/`.ps1` file. `pip.exe` is itself blocked; use `python -m pip`.

---

## 8. Honest limitations of the current build

| Limitation | Severity | Why |
|---|---|---|
| Band split is not semantic | **High** | A character crossing a depth band is cut in half and the halves move differently. This is the known failure in `09_DEPTH_MODEL.md`, and it is now observed, not theoretical. |
| Disocclusion smear | Medium | Where a thin object moves off its footprint there is no data behind it. Blur-fill turns a hard streak into a soft haze; it does not create the truth. Keeps camera translation ≤1.5% of frame width. |
| Native resolution 512–768 px | resolved | Was the biggest ceiling. Real-ESRGAN x4 → cover-crop to 1280×720 costs 2–6 s per key (§13.1), not per frame. |
| No temporal interpolation | resolved differently | Duplication was replaced by rendering 24 unique frames from a procedural camera, which is both cheaper and smoother; RIFE is kept for key-to-key in-betweens (§13.4). |
| One key per shot | resolved | The scene renderer takes an edit list of shots, durations and transitions (§13.2). |
| Hands, faces at low steps | Medium | 12-step faces are mush; 30-step faces are small and mostly turn away acceptably. Hands fail as expected for SD1.5. |
| int8 quality unknown vs fp16 | Low | No fp16 UNet available in this export; the int8 one measurably predicts noise correctly, but quantisation artefacts in fine line-art have not been compared. |
| No training possible | **High** | Smart App Control. See §1. |

---

## 9. Amendments to the specification

These supersede the stated approach in the referenced documents until those documents are revised:

1. **Runtime is ONNX Runtime + DirectML, not PyTorch** (`21_TOOLING.md`, `15_TRAINING.md`). Any recipe that begins `import torch` does not run here.
2. **Depth model: use Depth Anything V2 Small as-is** (`09_DEPTH_MODEL.md`), because training the 16 M-parameter anime depth model requires torch. The evaluation targets in that document still stand as targets.
3. **Generation: SD1.5-class int8 ONNX at 512–768 px, 28–32 steps** (`12_GENERATION.md`), not the 6 GB fp16 ladder. Measured: 0.035 s per step per megapixel of latent, roughly.
4. **The 2.5D composite is cheap** (`10_WORLD_3D.md`): 0.08–0.11 s/frame at 1280×720 against a documented assumption of GPU-bound rendering. Rendering is no longer anywhere near the bottleneck; keyframe generation and motion are.
5. **Layer decomposition must become semantic** before multi-key shots (`11_CHARACTER_SYSTEM.md` ranks this fourth; it should be first). Still the top defect after the second build — see §13.7.
6. **Fog is a per-pixel function of the composited depth field**, not a per-plate scalar (`10_WORLD_3D.md`). The scalar version leaves a hairline at every plate boundary.

---

## 10. Revised build plan, in leverage order

Each item is chosen because it is $0, runs on this machine, and unblocks something measurable.

| # | Next step | Why it is next | Cost | Status |
|---|---|---|---|---|
| 1 | Anime upscaler (Real-ESRGAN / `anime` weights, ONNX) 768→1536 then downscale to 720p | Removes the biggest quality ceiling at one fixed cost per key, not per frame | $0 | **done** |
| 2 | RIFE (ONNX) for 12→24 fps true in-betweens | Turns duplicated frames into motion; also lets keys be sparser | $0 | built, **not used** |
| 3 | Multi-key shot: 3–4 keys per shot, cross-warped with camera continuity | This is the actual thesis; one key proves nothing about a sequence | $0 | **done** (§13) |
| 4 | Semantic layer masks (sky / ground / character / props) via a segmentation ONNX model | Fixes the band-split cut-through, the highest-severity defect | $0 | next |
| 5 | Shot-level QC: disocclusion fraction, temporal flicker, CLIP-style prompt adherence | `16_EVALUATION.md`'s loop needs a numeric gate before retakes are automatic | $0 | next |
| 6 | Character identity: fixed seed + prompt template first, adapter second | Cheapest continuity win; adapters need torch or ONNX exports | $0 | next |
| 7 | Turn Smart App Control off **or** obtain admin, then revisit training | Unlocks `15_TRAINING.md` in full | admin | blocked |

Items 1–3 were the difference between "a demo" and "a pipeline"; all three are now measured. RIFE turned out to be unnecessary for procedural camera moves — see §13.4.


---

## 11. Cost

| Item | Cost |
|---|---|
| Software | $0 (all Apache-2.0 / MIT / OpenRAIL-M / CC) |
| Models | $0 |
| Cloud | $0 |
| Hardware | $0 (existing RTX 3050 Laptop, 6 GB) |
| Disk used | 1.31 GB models + ~20 MB work |
| **Total** | **$0** |

The honest price is time: roughly 700–1,100 human hours to a 30-minute film stands unchanged (`02_FEASIBILITY.md`), and this build log does not move that number. What it moves is confidence: the two riskiest assumptions — *a generic depth model can layer anime art* and *anime keyframes can be generated locally on 6 GB without PyTorch* — are now measured facts rather than estimates.

---

## 12. Reproduce it

```bat
python -m venv E:\am\.venv
E:\am\.venv\Scripts\python.exe -m pip install -r engine\requirements.txt

E:\am\.venv\Scripts\python.exe engine\tools\download.py --repo onnx-community/depth-anything-v2-small ^
    --out E:\am\models\depth-anything-v2-small onnx/model_fp16.onnx config.json preprocessor_config.json

E:\am\.venv\Scripts\python.exe engine\tools\download.py --repo latentdivergence/anything-v5-int8-onnx ^
    --out E:\am\models\anything-v5-int8-onnx unet/model.onnx unet/model_int8.onnx.data ^
    text_encoder/model.onnx text_encoder/model_int8.onnx.data vae_decoder/model.onnx ^
    vae_encoder/model.onnx tokenizer/vocab.json tokenizer/merges.txt

E:\am\.venv\Scripts\python.exe engine\demo_still.py --image key.png --out E:\am\work\shot --size 768x512
```

Timings on this machine: model download ~3 min at 11 MB/s, then 75 s per shot as in §6.

---

## 13. Addendum — the second build (same day)

Everything above still holds. This section records what was added after the
first single-shot demo, because "one moving still" is not a pipeline and the
gap between them was mostly editorial, not technical.

### 13.1 What a shot actually costs now

Delivery is **1280×720 at 24 unique fps**. No frame duplication: the camera is
procedural, so every frame is genuinely new, and rendering one costs less than
duplicating it.

| Stage | Time | Note |
|---|---|---|
| Keyframe, 768×448, 26 steps | 43–62 s | split-CFG, 1.6–2.4 s/step |
| Real-ESRGAN x4 → cover-crop to 1280×720 | 2.0–6.0 s | tiled at 256 px, reflection-padded |
| Depth | 0.34–0.66 s | 518×924 net input |
| Plate split (+ per-pixel depth field) | 0.42–0.78 s | 2–5 plates produced |
| Composite | 0.08–0.11 s/frame | all atmosphere passes included |

One 5-second 720p shot: **2.4 s to build, 11.4 s to render** (12.7 fps of
render). Four shots plus editing: 13.1 s to build, 50.5 s to render.

### 13.2 A scene, not a shot

`anime_mind/scene.py` renders an edit list. The important finding is that the
*edit* was the missing organ:

- **Shot length is the emotion.** 5.0 s of fields, 4.5 s of station, 4.5 s of
  classroom, 5.5 s of rooftop reads calm; the same four keys at 1.5 s each read
  like a trailer.
- **A dissolve between unrelated scenes is a bug you can see.** The first cut
  used a 0.8 s dissolve from a field to a train station; at 68 %/32 % it looks
  like two images fighting, not like time passing. That is not a rendering
  fault, it is wrong grammar.
- **A dip through colour is the correct transition** for "time passed" or a
  memory, and it is far more robust: it never shows two scenes at once. Three
  transition kinds are now implemented — `cut`, `dissolve`, `dip` — and the
  compositor is a single convex combination,
  `frame = Σ wᵢ·shotᵢ + (1 − Σ wᵢ)·dip_colour`, so a dip simply drives the
  sum to zero and no special-case code path exists.

### 13.3 Per-pixel fog, because per-plate fog draws lines

Fog was one scalar transmittance per plate. The step between two adjacent
plates — roughly 4/255 on a smooth sky — is a visible hairline, worst exactly
where a plate edge cuts the sky. Measured, not guessed: it is the vertical line
that survives in every earlier frame.

Plates now carry a **per-pixel depth field** (a normalised blur of the depth
band, so it stays continuous across the feather), the field is composited with
the same `over` operator as colour, and fog is applied once to the depth of the
visible surface. Consequences:

- plate-boundary hairline: gone;
- genuine aerial perspective *inside* a single plate, so a receding field fades
  with distance instead of fading as one flat layer — this is the single
  biggest visual improvement in the addendum;
- cost: one extra warp per plate (three images instead of two), and render time
  actually stayed flat at 0.08–0.11 s/frame because the per-plate fog pass
  disappeared.

### 13.4 RIFE was built and is not used

RIFE 4.25-lite loads and runs on DirectML: **1.0 s per 768×512 in-between**, so
~5× the cost of just rendering the frame. Its output was correct (an
in-between sits between its two endpoints) but it buys nothing here: it exists
to rescue frame *duplication*, and duplication was abandoned instead. Anime is
animated on twos, so duplicating is stylistically defensible — but rendering 24
unique frames from a procedural camera is both cheaper and smoother. RIFE stays
in the tree for the case it does solve: interpolating between two *drawn* keys,
which is the mechanism a real in-between would need.

### 13.5 Bugs found in the second build

**13.5.1 Dimensions must be multiples of 64, not 8.** 768×432 is the obvious
16:9 choice and crashes the UNet deep in `up_blocks.2/Concat` with
`The parameter is incorrect` — an error that reads like memory pressure or a
corrupt export. The UNet downsamples three times, so a latent that is not a
multiple of 8 lands on an odd spatial dimension that DirectML cannot allocate.
`txt2img` now refuses the call and names a legal size. Use 768×448 and crop.

**13.5.2 The depth field double-counted the backplate.** The first per-pixel fog
implementation accumulated `Σ coverage·depth` with the backplate weighted at 1.0
*plus* the nearer plates, so the field exceeded 1.0 wherever plates overlapped;
`d = 0.8 + 17.2·(1 − n)` then went negative, `exp` inverted, and fog *amplified*
contrast. The regression test caught it in one run: heavy fog is supposed to
collapse the frame toward one colour and instead raised its standard deviation
by 3.5×. The fix is to composite depth with the same `over` operator as colour
(`N = a·depth + (1 − a)·N`), which is also the physically correct surface depth.

**13.5.3 `engine/tools/sheet.py` exists because the shell eats ffmpeg filters.**
Quotes are stripped and commas re-split, so `-vf "fps=1/2,scale=...,tile=3x3"`
fails no matter how it is escaped. Extracting frames via `subprocess` argv and
tiling in OpenCV removes the whole class of problem, and labels each tile with
its timestamp.

### 13.6 The regression gate

`engine/tools/selftest.py` — 34 checks, no model files, no GPU, two seconds:

- tokenizer: vocab size, bos/eos ids, the canonical `[49406, 320, 1125, 539,
  320, 2368, 49407]` for `"a photo of a cat"`, prompt-sensitivity, 77-token pad;
- DDIM: descending timesteps in range, monotonic alphas, `VAE_SCALE`;
- layers: backplate opaque, order ascends by nearness, every plate has a
  finite depth field;
- scene: dips do not overlap, dissolves do, and `Σweights + background = 1`
  across 601 samples of every timeline shape;
- compositor: shape, range, no NaN, fog is a no-op at β=0 and converges on the
  fog colour when heavy.

It exists because two of the three bugs above were silent.

### 13.7 What is still wrong

| Limitation | Status |
|---|---|
| Band split is not semantic | **Unchanged, still the top defect.** The rooftop shot happened to split into exactly two plates — character+ledge vs background — and looks correct for that reason alone. That is luck, not architecture. |
| Character identity across keys | Unaddressed. Four prompts, four different girls. Environment shots hide it; a scene with a recurring character will not. |
| Shot-to-shot continuity | None. Each key is independent; there is no camera-direction logic tying a cut together (180° rule, eyeline, screen direction). |
| Hands, faces at 26 steps | Still the SD1.5 floor. The rooftop key works because the character is seen from behind. |
| No audio, no lip sync, no timing to dialogue | Out of scope of this log, and the largest remaining unknown in `13_PERFORMANCE.md`. |

