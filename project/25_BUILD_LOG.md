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

E:\am\.venv\Scripts\python.exe engine\tools\download.py --repo RekluzLabs/realesrgan_anime6b.onnx ^
    --out E:\am\models realesrgan_anime6b.onnx

E:\am\.venv\Scripts\python.exe engine\tools\download.py --repo skytnt/anime-seg ^
    --out E:\am\models\anime-seg isnetis.onnx

E:\am\.venv\Scripts\python.exe engine\tools\download.py --repo Xenova/segformer-b0-finetuned-ade-512-512 ^
    --out E:\am\models\segformer-ade-b0 onnx/model_fp16.onnx config.json

E:\am\.venv\Scripts\python.exe engine\tools\download.py --repo t9749/rife-4.25-lite-onnx ^
    --out E:\am\models rife_v425lite.onnx

E:\am\.venv\Scripts\python.exe engine\demo_still.py --image key.png --out E:\am\work\shot --size 768x512

E:\am\.venv\Scripts\python.exe engine\tools\keys.py --sheet engine\examples\keys_example.json ^
    --out E:\am\work\gen

E:\am\.venv\Scripts\python.exe engine\scene.py --edit engine\examples\scene_example.json ^
    --out E:\am\work\scene4\scene.mp4 --qc
```

Timings on this machine: model download ~3 min at 11 MB/s, then 75 s per shot as in §6.
The extra models added in §14 bring the model directory to **1.60 GB** on disk.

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

---

## 14. Addendum — the third build: semantic plates (2026-12-16)

Everything above still holds except the structural defect named in §13.7. This
section records how it was fixed and what the fix measured. The short version:
**plates now come from semantic regions, the character is one matte-defined
rigid plate, and the backplate is the key itself with her rebuilt behind by row
interpolation.** The band split survives as `--plates depth` fallback.

### 14.1 Depth is a figure-ground separator, not a scene reconstructor

Depth Anything V2 Small (the fp16 ONNX graph, identical on DirectML and CPU)
returns a hard `0.0` for **48–67 % of the frame** on 13 generated anime keys.
The rooftop key is **67.6 % clamped**. Everything past the near/middle ground
has literally no depth value, so a quantile band split collapses the far half
of the image into one flat plate — a far plate that cannot parallax. That was
the real reason the band-split scene moved like cardboard.

The depth model is still used, but only where it is informative.

### 14.2 SegFormer-B0 supplies the structure

`Xenova/segformer-b0-finetuned-ade-512-512` (`onnx/model_fp16.onnx`, 7.9 MB,
150 ADE20K classes) segments each upscaled key. Input is rounded to a multiple
of 32; non-square 768×448 works. Measured **0.58–1.44 s per key** on DirectML.

Region rules (`anime_mind/semantic.py`):

- A region gets one nearness: the median depth of its *informative* pixels where
  the depth model measured any, otherwise a class prior scaled into the gap
  below the nearest measured region:
  `floor = min(0.9 · min(measured region median), 0.25)`.
  Unmeasured regions can therefore never leapfrog a measured one — sky stays
  behind the tree, the tree stays behind the road.
- The masked character is always the nearest region, with a dilated guard ring
  cleared from every background region so no background plate carries a sharp
  sliver of her.
- Regions below `drop_below = 0.02` nearness are not emitted. At the camera
  amplitudes used here their motion is under a pixel; emitting them would only
  duplicate the backplate through another resample. (The station key's
  `sky+4`, 1.8 % coverage, disappears this way.)
- Region count is capped at the layer budget (`max_regions`, default 5). The
  four scene keys produced 5–6 plates each:

| Key | Regions emitted (farthest → nearest) |
|---|---|
| `sc_road.png` | earth+6, tree+14, tree+7, grass+2, tree |
| `sc_station.png` | windowpane+3, wall+4, ceiling, floor |
| `sc_classroom.png` | wall+10, table+4, table+8, chair+3, table |
| `sc_rooftop.png` | building+3, building+1, road+1, **subject** |

Region names are debug labels from ADE20K, not a claim that the classifier
understood anime; what matters is that boundaries fall between objects, never
through one.

### 14.3 The character is one rigid plate

`skytnt/anime-seg` (`isnetis.onnx`, 176.1 MB, 1024×1024 input) makes a soft
float matte. Measured **0.20–0.21 s per key**. On the four scene keys only
`sc_rooftop.png` had a usable subject (15.0 % coverage); the three environment
keys measured 0.0 % and were skipped without a plate. A matte outside
1.5–92 % coverage is ignored by design — an empty or full-frame matte carries
no layer information.

Hidden trap, confirmed and documented in `matte.py`: feed **BGR** with RGB
mean/std `[0.406, 0.456, 0.485] / [0.225, 0.224, 0.229]`. Converting to RGB
first gives a subtly wrong mask.

### 14.4 The backplate is the key, not the farthest region

First attempt made the farthest semantic region opaque and used it as the
backplate. Region masks tile the frame, but their feathered edges do not, so
every seam showed backplate colour. When the far region was `sky+4` (station
key, 1.8 % coverage), those seams leaked sky blue across the building as white
splotches.

The backplate is now **the key itself with the character rebuilt behind her**,
at nearness 0. Being the key, any seam leaks the exact pixels that belong
there: a still frame is pixel-exact and a moving one shows a thin correct-
coloured halo.

### 14.5 Holes are row-interpolated, not inpainted

Inpainting was tried and rejected on measured evidence:

- `cv2.inpaint` Telea/NS at full 720p costs ~2.5 s and is slow on a large
  connected hole; at quarter res it is 20–115 ms but both methods converge to a
  **pale average of her rim-lit outline** across the 250×450 character hole —
  visible as a body-shaped ghost where the backplate is exposed.
- A background horizon is nearly constant in `y` and linear in `x`, so
  interpolating each row between its nearest known left and right pixels is the
  correct model, not an approximation. `_row_interp` is ~10 ms at 720p and
  seamless by construction at both hole edges. Rows with no known pixel at all
  fall back to the nearest populated row.

Only the backplate is filled. Every other region plate keeps the key's own RGB
in its holes and is only ever sampled through its own feathered rim. This cut
`split_s` (semantic split + renderer construction) from 3.5 s to ~0.9–1.6 s.

### 14.6 Premultiplied key and the guard-ring trap

At soft matte values the key is already **premultiplied**: a hair pixel at
matte 0.4 is 40 % hair over 60 % sky. Drawing it at alpha 0.4 over the
backplate blended the sky in a second time and frosted her hair white.
Measured on a head crop (x 640–960, y 40–360, frame 0 before the camera was
fixed): mean abs difference 0.1023, p99 0.611. Fix: un-premultiply the subject
plate against `base` with an alpha floor of 0.3,
`rgb_plate = (key − (1 − a)·base) / max(a, 0.3)`.

Symptom 2: `regions()` leaves a dilated guard ring around the subject, so at
rest those 3–4 px showed backplate fill as a halo tracing her silhouette.
Extending the subject alpha over the ring fixed rest-frame identity
(rooftop mean 0.00113 → 0.00022) but turned the ring into a moving copy of her
outline — a clearly visible sliding rim at 24 fps. Reverted; a faint static
halo is the cheaper artefact.

### 14.7 Every camera path now starts at rest

All presets used to start mid-move (`dolly` at −1.4 %, `pan_right` at −2 %,
`drift` at −0.5 %…). So frame 0 was already displaced, already disoccluded, and
the generated key — the only ground truth in the shot — was never actually
shown. Each preset now starts at exactly zero camera and reaches the same end
point, keeping the full sweep.

With all effects off (`grade_on=False`, no fog/dust/grain/bloom/CA), zero
camera reproduces the key:

| Key | Plates | mean abs diff | p99 | max | px > 0.2 |
|---|---|---|---|---|---|
| `sc_classroom.png` | 6 | 0.00000 | 0.0000 | 0.0000 | 0 |
| `sc_station.png` | 5 | 0.00000 | 0.0000 | 0.0000 | 0 |
| `sc_rooftop.png` | 5 | 0.00113 | 0.0303 | 0.8578 | 1273 (0.138 %) |

The rooftop residual is the matte tail: where `0.01 < matte < 0.3` the
un-premultiply floor clips, and the guard ring shows the backplate fill. No
other pixels differ.

### 14.8 Re-rendered scene and what it cost

Same 4-shot edit list (`E:\am\work\scene1.json`), semantic plates. Build is
`key + depth + matte + (seg + regions + split + renderer)`:

| Shot | key (s) | depth (s) | matte (s) | seg+split (s) | of which seg (s) | total build (s) | plates |
|---|---|---|---|---|---|---|---|
| `sc_road.png` | 3.40 | 2.45 | 0.21 | 1.60 | 1.44 | 7.7 | 6 |
| `sc_station.png` | 3.34 | 1.37 | 0.20 | 0.85 | 0.67 | 5.8 | 5 |
| `sc_classroom.png` | 3.26 | 1.49 | 0.21 | 1.14 | 0.87 | 6.1 | 6 |
| `sc_rooftop.png` | 3.36 | 1.57 | 0.21 | 1.20 | 0.58 | 6.4 | 5 |

Render: 468 frames, 19.5 s, **264.3 s = 0.565 s/frame (1.77 fps, 0.07×
realtime)**. The depth-band v1 render was 50.5 s = 0.108 s/frame (9.26 fps).

That 5× gap is **not** the semantic compositor. During the semantic run the
whole machine was in a slower CPU/GPU state: the same depth inference that
measured 0.34–0.66 s in §13 measured 1.37–1.57 s here (2–3× slower), and a
frame profile showed per-plate triple warps at 32 ms (standalone 1410×850
warpAffine: 1.8–3.4 ms at 20 threads), fog 26 ms, dust 49 ms, bloom 26 ms,
CA 38 ms, grade 58 ms, total ~409 ms. The semantic path does the same three
warps per plate with 5–6 plates instead of 5. Both numbers are recorded here;
do not average them — re-benchmark on an idle, AC-powered machine before
comparing absolute throughput.

### 14.9 QC: structural flicker and visual comparison

Effects off, 72 frames of a 3 s `pan_right` at 24 fps equivalent, mean absolute
difference between consecutive frames:

| Key | mean | p95 | max |
|---|---|---|---|
| `sc_classroom.png` | 0.0009 | 0.0013 | 0.0013 |
| `sc_rooftop.png` | 0.0024 | 0.0035 | 0.0035 |
| `sc_station.png` | 0.0035 | 0.0050 | 0.0051 |

No popping; frame-to-frame change is smooth and dominated by plate motion. By
eye, the dashed silhouette seams left on her arm and skirt by the depth-band
cut are gone in the semantic render at 4.2 s and 18.6 s.

### 14.10 The regression gate gained 15 semantic checks (49 total at that point)

15 new checks in `engine/tools/selftest.py`, using a synthetic label map,
depth map and matte — no model files, no GPU:

- regions: expected regions found, sky farthest, subject nearest, unmeasured
  cannot leapfrog measured, masks do not overlap, depth field in 0..1, sky
  ordinal at two floor values, class prior orders tree behind person, merge cap
  honoured;
- `fill_behind`: known pixels untouched, fill continuous at both hole edges;
- `split_semantic`: backplate fully opaque, subject plate is un-premultiplied
  so alpha-compositing it over the backplate reproduces the key, zero camera
  reproduces the key outside the subject.

### 14.11 What is still wrong

| Limitation | Status |
|---|---|
| Guard-ring halo | 3–4 px ring around the subject belongs to no region plate, so the backplate fill shows there at rest. Extending subject alpha over it created a sliding outline at 24 fps. Faint static halo accepted. |
| Disocclusion | Plates have no pixels beyond their own footprint. Moving exposes the backplate fill (row-interpolated through the character). Camera amplitudes stay small (≤4 % pan); content-aware background completion is future work. |
| ADE20K on anime | SegFormer was trained on natural photos. Boundaries are clean on these keys, but labels are sometimes odd (`tree+14`, `wall+10`); treat region names as debug output, never as semantic truth. |
| Character identity across keys | Partly addressed in §15.5 with a fixed-seed prompt template; true identity preservation still needs adapters or a reference (see `11_CHARACTER_SYSTEM.md`). |
| Shot-to-shot continuity, hands/faces, audio | Unchanged from §13.7. |

---

## 15. Addendum — fresh install, matte hardening, shot QC (2026-12-26)

`E:\am` had been wiped between builds; this section records rebuilding it from
scratch and the three defects that only showed up once the pipeline ran again
on freshly generated keys.

### 15.1 Rebuild

1. Recreated `E:\am\.venv` with Python 3.11.9 and installed
   `engine/requirements.txt` (numpy 2.4.6, opencv-python-headless 5.1.0.95,
   onnxruntime-directml 1.24.4, onnx 1.23.2, pillow 13.0.0). Providers report
   `['DmlExecutionProvider', 'CPUExecutionProvider']`.
2. Re-downloaded the six ONNX model families with the commands in §12: depth 47.3 MB,
   Anything V5 int8 1.28 GB, ISNet 167.9 MB, SegFormer fp16 7.6 MB, Real-ESRGAN
   17.5 MB, RIFE 21.6 MB — **1.60 GB** on disk.
3. Regenerated the four keys deterministically with the new
   `engine/tools/keys.py` and `engine/examples/keys_example.json` (768×448,
   26 steps, cfg 7.5):

| Key | Seed | Wall clock | UNet s/step |
|---|---|---|---|
| `sc_road.png` | 11 | 49.1 s | 1.61 |
| `sc_station.png` | 22 | 66.7 s | 2.54 |
| `sc_classroom.png` | 33 | 67.5 s | 2.56 |
| `sc_rooftop.png` | 44 | 68.3 s | 2.59 |

The fresh rooftop key is a front-facing girl on the right of a densely
detailed city, not the simpler back-view of the previous key. That difference
exposed §15.2.

### 15.2 ISNet matte must run on the unenhanced key

On the new rooftop key, ISNet's mask leaked tinted haze over the whole city
and the sunlit roof ledge. Coverage (`matte > 0.5`) of the same drawing under
different inputs:

| Input to ISNet | Coverage |
|---|---|
| raw 768×448 | 23.93 % |
| raw resized to 1280×720 (cubic) | 23.57 % |
| raw resized to 1280×720 (Lanczos) | 23.61 % |
| Real-ESRGAN ×4 → cover 720p | 50.55 % |
| Real-ESRGAN ×4 → cover 720p → sharpen 0.35 | **72.83 %** |
| Real-ESRGAN ×4 → down to 768×448 → cubic 720p | 36.29 % |

The BGR/RGB channel order and square-pad/stretch differences were only
1–2 percentage points (48.2–66.9 % across all four with ESRGAN); the dominant
cause is the **upscaler's texture sparkle plus sharpening halos** on a busy
background. On the earlier, simpler key the enhanced matte happened to be
clean at 15 %; it was never robust.

The failure was not cosmetic: `regions()` clears a dilated guard ring around
`matte > 0.1`. With 72.8 % leak, that guard covered almost the entire frame,
wiped the background semantic regions (`[sky+1, building, building, subject,
wall]`) and left the subject plate with invented edges. QC caught it:
identity `hot_frac` 0.00955 (0.955 %) > 0.5 % threshold.

Fix in `Shot.build` / `prepare_key`: return a third array, `matte_key`, which
is `fit(raw, size, mode="cover")` — the same geometry, without Real-ESRGAN or
sharpening — and pass it to ISNet. The mask is inferred at 1024×1024 and
downsampled, so nothing is lost. Rooftop coverage becomes **24.1–24.5 %**, and
regions return to five sensible plates: `[sky+4, building, building+1,
floor+1, subject]`.

### 15.3 The backplate fills only the solid core

With the clean matte, the rest frame still failed identity: 5326 pixels
(0.58 %) differed by > 0.2, mean 0.00575. Cause: the backplate was filled
wherever `matte > 0.01`, including the soft hair fringe. Un-premultiplying the
fringe against an *invented* base needs RGB outside 0..1; clipping then breaks
the rest-frame identity. Lowering the alpha floor from 0.3 to 0.05 barely
changed it (5295 px) because clipping, not the floor, was the mechanism.

Fix in `split_semantic`: `fill_behind(..., hole_below=0.5)` fills the
backplate only under `matte >= 0.5`. In the fringe the base stays the key
itself, so un-premultiplying gives `plate_rgb = key` exactly and the plate
reproduces the key at rest without clipping. Result: **122 hot pixels
(0.013 %)**, mean 0.00100; the remainder lie at matte 0.52–0.71 where the fill
estimate is wrong by up to 0.36 — invisible, and well below the previous
key's 0.138 %.

### 15.4 Shot QC gate

`engine/anime_mind/qc.py` formalises three deterministic measurements on the
built plate stack (atmosphere passes off):

- **identity** — rest frame vs the delivery key (mean, p99, max, hot fraction
  of pixels > 0.2);
- **flicker** — mean / p95 / max absolute difference between consecutive
  sampled frames along the camera path;
- **exposed_fill** — fraction of the frame where a nearer plate has moved off
  the hole that `fill_behind` invented in the backplate (actual visible
  disocclusion, not an estimate).

`scene.py --qc` runs it per shot, stores the report under `per_shot[].qc`, and
exits non-zero on any threshold breach (thresholds in `qc.py`). 8 synthetic
checks were added to `selftest.py`; the identity prompt template adds 4 more;
the gate is now **60 checks**.

### 15.5 Deterministic keys and the identity template

`engine/tools/keys.py` reads a JSON sheet (prompt, negative, seed, size, steps,
cfg, optional `{character}` placeholder) and writes `keys.json` alongside the
images, so the working directory is disposable. `engine/anime_mind/identity.py`
expands one canonical character description and fixed base seed from a
`character` block; environment shots without the placeholder never inherit the
character seed. This removes avoidable drift; it is **not** identity
preservation across poses or expressions.

### 15.6 Rebuilt scene measurements

Build (`scene.py --qc --no-encode`):

| Shot | build (s) | plates | regions (farthest → nearest) |
|---|---|---|---|
| `sc_road.png` | 3.0 | 6 | `sky+1, earth+13, tree+4, earth+7, land` |
| `sc_station.png` | 2.4 | 5 | `sky+9, painting+2, wall+9, ceiling+5, floor+3` |
| `sc_classroom.png` | 2.5 | 6 | `windowpane+4, floor+8, floor+3, floor+9, chair+3` |
| `sc_rooftop.png` | 2.5 | 5 | `sky+4, building, building+1, floor+1, subject` |

(Region lists are the debug output before the `drop_below = 0.02` filter, so
the emitted plate count is one backplate plus the regions that survive it.)

QC (`--qc --no-encode`):

| Shot | identity mean | hot_frac | flicker mean / max | exposed fill max | verdict |
|---|---|---|---|---|---|
| `sc_road.png` | 0.00000 | 0.00000 | 0.0024 / 0.0034 | 0.0000 | PASS |
| `sc_station.png` | 0.00000 | 0.00000 | 0.0040 / 0.0064 | 0.0000 | PASS |
| `sc_classroom.png` | 0.00000 | 0.00000 | 0.0014 / 0.0021 | 0.0000 | PASS |
| `sc_rooftop.png` | 0.00087 | 0.00013 | 0.0060 / 0.0087 | 0.0048 | PASS |

Full `scene.py --qc` render: **468 unique frames, 19.5 s at 1280×720 / 24 fps,
84.8 s = 0.181 s/frame (5.52 fps, 0.23× realtime)**, libx264 CRF 16, output
`E:\am\work\scene4\scene.mp4`. That is the machine in its normal state again
(compare the 264.3 s throttled run in §14.8); the semantic path with 5–6 plates
is now close to the 0.108 s/frame band-split baseline.

### 15.7 What is still wrong after §15

| Limitation | Status |
|---|---|
| ISNet leak on busy backgrounds | Mitigated for upscaler texture by running on the plain key; the model can still over-segment when a character and foreground prop share tone. A geometric/shape prior would be the next step. |
| Identity across shots | Prompt+seed template only; no face reference. |
| Disocclusion / guard ring | Unchanged from §14.11; now measured per shot by `--qc`. |
| RIFE interpolation | Still unused; 24 unique fps is direct. |

---

## 16. Development test matrix (2026-12-26)

The ask was to test every possible case: 100+ named development test cases
covering the working engine, with the workflow explained and every document
updated to state what actually works. This section records the matrix, the
measured run, the bugs it found, and where each document's claims are checked.

### 16.1 Layout and commands

A single runner, `engine/tools/testcases.py`, registers named cases from three
modules (`cases_core.py`, `cases_stack.py`, `cases_real.py`) and prints one
line per case with its observed value. Cases raise `AssertionError` (via
`need`) to fail, or `Skip` when optional files are absent; each case gets its
own scratch directory under a temp folder, removed unless `--keep`.

```bat
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py                 :: 149 synthetic
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --real ^
  --json E:\am\work\tests\report.json                                    :: + 27 real
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --group plates --verbose
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --real-only
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --list
E:\am\.venv\Scripts\python.exe engine\tools\selftest.py                  :: 60 checks
```

| Module | Groups | Cases | Needs |
|---|---|---|---|
| `cases_core.py` | `image_ops` 9, `camera` 11, `parallax` 20, `atmosphere` 20, `layers` 10, `tokenizer` 1, `ddim` 3 | 74 | NumPy/OpenCV only (FFmpeg not required) |
| `cases_stack.py` | `semantic` 17, `plates` 14, `identity` 5, `qc` 8, `scene` 14, `render` 10, `cli` 7 | 75 | FFmpeg for encoder cases; no model files; `cli` runs the real entry points as subprocesses |
| `cases_real.py` | `real-assets` 7, `real-models` 10, `real-pipeline` 10 | 27 | `E:\am\models`, `E:\am\work\gen`, `E:\am\work\random`; DirectML; model sessions cached across cases |

Synthetic cases use tiny arrays (e.g. 72×128 plates, 160×90 encodes) so the
whole fast suite stays under seconds. The `cli` group runs `selftest.py`
(asserting exit 0 and ≥ 60 `ok` lines), `scene.py --help` (asserting the
`--qc`, `--qc-samples`, `--no-matte`, `--no-upscale`, `--plates`,
`--no-encode` flags), `keys.py`/`sheet.py`/`demo_still.py --help`, `keys.py`
skip-path manifest writing without loading SD15, the missing-character
rejection, and `testcases.py --list` itself (which must list ≥ 100 cases and
report the totals).

### 16.2 Measured run on the build machine

Environment: `E:\am\.venv` Python 3.11.9, numpy 2.4.6, opencv-headless
5.1.0.95, onnxruntime-directml 1.24.4, onnx 1.23.2, pillow 13.0.0; providers
`['DmlExecutionProvider', 'CPUExecutionProvider']`; 8 required ONNX graphs
475.1 MB (1.60 GB models on disk including the unused VAE encoder).

| Run | Result | Wall time |
|---|---|---|
| `testcases.py` (149 synthetic) | **149 passed, 0 skipped, 0 failed** | 6.3 s |
| `testcases.py --real` (176 total) | **176 passed, 0 skipped, 0 failed** | 62.3 s |
| `testcases.py --real --group real-models` (10) | 10 passed | 22.3 s |
| `testcases.py --real --group real --json E:\am\work\tests\report.json` | 27 passed | ~55 s |
| `selftest.py` | 60 checks, all pass | — |

Selected observed values from the real cases (all recorded in
`E:\am\work\tests\report.json`):

| Case | Measurement |
|---|---|
| SD1.5 text encoder | shape `(1, 77, 768)`; same prompt identical; different prompts mean abs diff 0.644 |
| SD1.5 1-step 64×64 | deterministic per seed, differs across seeds; total 0.64–1.39 s; CFG=2.0 0.5–0.9 s vs CFG=1.0 0.14–0.2 s |
| Depth Anything V2 Small | input 882×518 (÷14), bounds 0..1, `z = 1 - disp`, 23.4 % zeros; repeat max diff 0.0 |
| Real-ESRGAN tiling | 64→256 tile-vs-whole mean diff 0.0035, brightness shift 8.6e-05; 100×300 at 128 px tiles diff 0.0001 |
| RIFE | identical frames err 0.0002; midpoint differs from both inputs by > 0.02 |
| `prepare_key` | plain == `matte_key` without upscale; with upscale, `matte_key` = plain cover fit, delivery key differs by mean 4.9/255, supersampled 3072×1792 |
| ISNet | plain key coverage 24.05 % (15–35 % window), deterministic; sharpened ESRGAN key 72.78 % (leak) |
| SegFormer | 13 ADE20K classes on the rooftop delivery key; repeat agreement 1.0000 |
| Rooftop `Shot.build` | 5 plates `[backplate, building, building+1, floor+1, subject]`; subject 24.1 %; margin > 8 px |
| Rooftop QC | identity 0.00087 mean / 0.00013 hot; flicker 0.0060/0.0087; exposed fill 0.0048 — PASS |
| Rooftop `--no-matte` | 5 plates, no subject, identity 0.00000 — PASS |
| Road depth-band fallback | 4 bands `[back, mid1, mid2, near]`, identity 0.00040 — PASS |
| Classroom (environment key, matte on) | matte coverage 0.0 %, no subject plate, 6 plates — PASS |
| CLIP tokenizer | vocab 49408, bos/eos 49406/49407, canonical ids for "a photo of a cat"; punctuation decodes canonicalised |

### 16.3 Bugs found and fixed while building the matrix

Three engine changes came directly out of writing the cases; none broke
`selftest.py` (60 checks still pass).

1. **`semantic.prior_for` missed every `+N` class** — it stripped a trailing
   `+`, so `"sky+4"` did not match `"sky"` and fell back to
   `DEFAULT_PRIOR = 0.45`. In isolation this only affects the class-prior
   table; in composition merged regions were getting the wrong far placement.
   Fix: split on `+` and strip whitespace before lookup. Tested by
   `prior_for strips +N suffixes and whitespace`.
2. **Duplicate region names in `semantic.regions`** — after merging down to
   `max_regions`, a merged group name such as `c0+2` could collide with a
   single component that already used that suffix, producing two plates with
   the same name in reports and plate lists. Fix: on collision, advance to the
   next free `+k`. Tested by the merge-cap case and the connected-components
   case.
3. **Real-ESRGAN tile seams and brightness shift** — the old tiling widened
   each tile to full size and then copied the whole requested tile through
   its border, so tile-edge artefacts leaked into the interior at every
   `step = tile - 2*overlap` boundary. On a synthetic key this gave a
   tile-vs-whole mean abs difference of 0.0326 and a per-channel brightness
   drop of ~0.025; on random noise it was worse. Fix in `upscale.py`: centre
   each tile on its non-overlapping partition with `overlap` input pixels of
   context on interior sides (and clamp inside the frame for full-size tiles),
   then copy only the partition. After the fix: mean diff 0.0035, brightness
   shift 8.6e-05 at 32 px tiles, 0.0001 on a 100×300 frame at 128 px tiles.
   Production uses tile 256 / overlap 16. The tile-vs-whole real case now
   asserts diff < 0.02 and shift < 0.005.

Two expectation corrections, not engine changes: `fit(..., "stretch")` on a
uniform uint8 source can drift 1 level per channel through the resize
(assert per-channel spread ≤ 2, not global `min == max`), and halo image
comparisons in QC have an 8-bit quantisation floor (`identity` mean < 0.003,
hot fraction exactly 0 at rest). CLIP BPE tokenising punctuation into its own
`</w>` token is canonical behaviour and is asserted as
`"sunset, soft rain!" → "sunset , soft rain !"`.

### 16.4 Workflow rule and document updates

The workflow now has three gates:

1. **Commit gate** — `testcases.py` (149 synthetic, no models, ~6 s) and
   `selftest.py` (60 checks). Every engine change runs both.
2. **Machine / release gate** — `testcases.py --real --json
   E:\am\work\tests\report.json` (176 cases, ~62 s). Any change touching
   models, keys, plates, matte or upscaling must pass it on this machine.
3. **Shot gate** — `scene.py --qc` when building or rendering a scene; exits
   non-zero on an identity, flicker or exposed-fill breach.

Every `.md` file in the repo was updated to match the working state:

- `README.md`: status table now lists 176 cases and a Test workflow section.
- `engine/README.md`: Test section rewritten with the matrix layout, real
  case coverage, measured results and the bugs the matrix caught.
- `project/README.md`: status table refreshed (6 model families on disk, 4 keys +
  random case, 176 cases), plus a per-document verification table.
- `project/01`–`24`: each ends with a **Development test workflow — state at
  2026-12-26** section: what is implemented today versus still plan, which
  test groups verify the document, and the shared command block. Documents
  whose subject is not implemented (`06` ingest, `08` emotion model, `14`
  audio, `15` training, parts of `05`, `07`, `13`, `16`) say so explicitly and
  state that no test covers them, rather than implying a passing matrix is
  evidence for the plan.
- `project/25_BUILD_LOG.md`: this section.

### 16.5 What the matrix does not cover

- No ingest, annotation, emotion-critic, director, audio or training code
  exists, so those documents remain plans with a "nothing implemented" state.
- System RAM is still unmeasured; training remains blocked by Smart App
  Control (no PyTorch, no admin).
- Image quality is not tested — QC is deterministic structural checks
  (identity, flicker, exposed fill), not aesthetics. The contact sheets
  (`scene4/sheet.png`, `random/sheet.png`) were inspected by eye separately.
- Licence compliance is not machine-audited; SegFormer-B0's HF licence field
  is still empty and Anything V5 is OpenRAIL-M.
- The full 19.5 s render timing (84.8 s, 0.181 s/frame) and the random-case
  timings (key 72.5 s, build 6.1 s, 96 frames in 22.2 s) were measured in the
  sessions recorded in §15.6–15.7 and the random-case run; the matrix does
  not re-render full-size scenes on every run.

### 16.6 Files changed by this round

| File | Change |
|---|---|
| `engine/tools/testcases.py` | new runner/registry (`Case`, `case`, `Skip`, `need`, `run_one`, `select`, CLI, JSON report) |
| `engine/tools/cases_core.py` | new 74 synthetic cases (image ops, camera, parallax, atmosphere, layers, tokenizer, DDIM) |
| `engine/tools/cases_stack.py` | new 75 synthetic cases (semantic, plates, identity, QC, scene, render, CLI) |
| `engine/tools/cases_real.py` | new 27 real-model integration cases |
| `engine/anime_mind/semantic.py` | `prior_for` splits on `+`; region names deduplicated on collision |
| `engine/anime_mind/upscale.py` | tiled upscale copies only the non-overlapping partition with overlap context; docstring updated |
| all `.md` files | test workflow, working state and verification map (see §16.4) |

---

## 17. Standing test bench moved into the repository (2027-01-01)

### 17.1 What moved

The repeated-execution bench created on 2026-12-26 at `E:\am\train-test-150`
was moved completely into the repository at `bench/`; the old folder was
deleted after the move. There is no *training* code to move — training remains
blocked (Smart App Control, no admin, no PyTorch) — so the bench is the
project's only standing test code. Moved: `harness.py`, `make_scripts.py`,
`run_round.py`, `manifest.json`, all 176 scripts in `scripts/`, `README.md`,
`history.jsonl`, `latest_summary.json`, `state.json`, both console logs, and
the nine complete round directories (`round_0001`, `round_0003`–`round_0010`,
each 176 per-script JSON results + `round.json` + `summary.json` +
`round.log`).

Paths in the runner scripts are now relative to the repository:
`ROOT` is the `bench/` directory and `REPO` is `os.path.dirname(ROOT)`;
`make_scripts.py` writes `generated_from` dynamically; historical `dir` fields
in stored summaries/history were rewritten to the new location.

### 17.2 Unwanted / misplaced pieces removed and prevented

- Removed incomplete `runs\round_0002` (157/176 results) and
  `runs\round_0011` (160/176 results, two real-models SD15 processes aborted
  without result JSON when the session stopped — those were killed runs, not
  assertion failures).
- Removed the stale `round.lock`, the leftover `tmp\case_*` scratch
  directories, `scripts\__pycache__` and the old folder itself.
- `bench/run_round.py` now calls `cleanup_scratch()` on startup and after each
  round, and `quarantine_incomplete()` on startup: any `runs\round_NNNN`
  without `summary.json` is moved to `runs\_incomplete\round_NNNN-<stamp>` and
  is never counted as a round. Verified by planting a fake incomplete
  `round_0099` plus a `tmp\case_leftover` directory and a `STOP` file: the
  runner cleaned `tmp/`, moved the fake round to `_incomplete/`, honoured
  `STOP`, released the lock and exited 0.
- `bench/.gitignore` keeps runtime output (`runs/`, `tmp/`, logs,
  `history.jsonl`, `latest_summary.json`, `state.json`, `round.lock`, `STOP`,
  `__pycache__`) out of git; code, scripts and manifest are tracked.

### 17.3 Re-run after the move (2027-01-01)

Two full rounds were run from the new location with `run_round.py --rounds 2
--jobs 4`, plus single-script smoke checks before them (`001_s_image_ops...`
and `172_r_real_pipeline...`):

| Round | Scripts | Passed | Skipped | Failed | Wall time |
|---|---|---|---|---|---|
| 0011 | 176 | **176** | 0 | 0 | 183.3 s |
| 0012 | 176 | **176** | 0 | 0 | 173.1 s |

Combined with the nine complete historical rounds (176/176 each), every
complete round on record (11 rounds, 1,936 script runs) is **176 passed, 0
skipped, 0 failed**. Initial
rounds 1 and 3–10 took 194–327 s under the automated schedule; rounds 11–12
ran in 173–183 s (machine idle). The full 2026-12-26 automation expired after
24 h / 16 runs and its status is `done`; rounds 11–12 were manual. Result
artifacts live in `bench/runs/round_0011/` and `bench/runs/round_0012/`.

### 17.4 Document updates

| File | Change |
|---|---|
| `bench/README.md` | new: layout, commands, recovery rules, measured round table (rounds 1, 3–12) |
| `bench/.gitignore` | new: runtime output ignored |
| `README.md` | "Standing test bench (`bench/`)" section under Test workflow |
| `engine/README.md` | "Standing test bench (`bench/`)" section with runner commands |
| `project/README.md` | bench paragraph before the workflow rule; §25 row now §16–17 |
| `project/25_BUILD_LOG.md` | this section |

### 17.5 Unchanged

No training code or training dataset exists; system RAM is still unmeasured;
the QC gate and the 60-check `selftest.py` remain as before. The bench is a
repeated execution of the same 176 named cases, not new coverage.

## 18. One-command project run and data inventory (2027-01-01)

### 18.1 `engine/run_all.py`

New single entry point for the complete working pipeline:

```bat
E:\am\.venv\Scripts\python.exe engine\run_all.py
```

It checks the 7 pipeline-checked model files (`run_all.py` prints "7 checked"), checks the four keys in
`E:\am\work\gen` and skips generation when all are present (or regenerates
them with `--force-keys`), then runs `engine/scene.py --edit
engine/examples/scene_example.json --out E:\am\work\scene\scene.mp4 --qc`.
Options: `--tests` (runs `selftest.py` then `testcases.py --real` first),
`--no-encode`, `--no-upscale`, `--no-matte`, `--plates semantic|depth`,
`--work`, `--sheet`, `--edit`, `--out`, `--crf`, `--qc-samples`. It exits
non-zero if key generation, a test, or the QC gate fails.

### 18.2 `DATA.md`

New root document detailing all project data with measured values: the two
stores (repo vs `E:\am`), all model files with source, size, sha256 and
licence; the four generated keys plus the random-prompt case with prompts,
seeds, sizes, hashes and timings; the scene edit lists; the three rendered
MP4s with specs/hashes/QC; per-shot plate, matte, identity, flicker and
exposed-fill measurements; JSON schemas for the metrics/report/bench files;
test report data; and reproduction commands. It also records clearly that no
training dataset or checkpoint exists.

### 18.3 Fresh end-to-end render

`engine/run_all.py` was run once from the repo on 2027-01-01. The four keys
were skipped as present; all four shots built in 2.3–2.9 s each; the QC gate
passed 4/4 (identity 0.0 on the three environment shots and 0.00087 on the
rooftop; flicker max ≤ 0.0087; exposed fill ≤ 0.0048); 468 frames encoded at
109.26 s = 0.233 s/frame (4.28 fps, 0.18× realtime, whole command 133.3 s),
exit 0. The output is bit-identical to the 2026-12-26 `scene/scene.mp4`
(sha256 `67c2b568f35545e0…`, 43.48 MB). Console capture:
`E:\am\work\tests\run_all_console.txt`; metrics:
`E:\am\work\scene\scene_metrics.json`; both recorded in `DATA.md`.

### 18.4 Document updates

| File | Change |
|---|---|
| `DATA.md` | new: full data inventory |
| `engine/run_all.py` | new: one-command pipeline runner |
| `README.md` | "Run the complete project" section, `DATA.md` link, corrected bench round count (11) |
| `engine/README.md` | "Run the complete project (`run_all.py`)" section |
| `project/README.md` | links to `engine/README.md`, `DATA.md`, `bench/README.md`; corrected round count |
| `project/25_BUILD_LOG.md` | §17 counts corrected, this §18 |
| `bench/README.md` | corrected historical round description |

## 19. Learned visual-quality critic (ML) and 269-case matrix (2027-01-01)

### 19.1 What was implemented

A small supervised-ML component in `engine/anime_mind/learned.py`, pure
NumPy/OpenCV (no PyTorch, since torch DLLs remain blocked by Smart App
Control):

- `extract_features(image)` — 12 deterministic image features: luminance
  mean/std, p95−p5 contrast, saturation mean/std, Sobel edge density,
  colourfulness, warmth, luminance entropy, dark fraction, bright fraction,
  Laplacian sharpness.
- `degrade_image(img, kind, severity)` — 9 deterministic degradations (blur,
  noise, downscale, brighten, darken, contrast, saturation, JPEG, fade).
- `degrade_composite(img, severity)` — applies blur, noise, downscale,
  contrast, saturation, JPEG and fade at one shared severity, giving a
  monotonic synthetic quality label.
- `Standardizer`, `RidgeRegressor` (closed-form L2 ridge, predicts a 0..1
  quality score) and `LogisticRegression` (batch gradient descent with L2,
  predicts pass probability). Both learners are written from scratch with
  NumPy, are deterministic, and serialise to plain JSON.
- `synthetic_dataset(images, samples_per_image, seed)` — builds the labelled
  dataset (label `quality = 1 − severity`, pass class at ≥ 0.5).
- `CriticModel` — standardiser + ridge + logistic; `fit`, `predict_image`,
  `predict_features`, `feature_importance`, `report`, `to_dict`/`from_dict`,
  atomic `save` and validated `load` (`format: "anime-mind-critic"`,
  `version: 1`).
- `engine/tools/critic.py` — CLI: `train --images ... --out ...`, `report`,
  `score --image ... [--features]`. Directory inputs skip `sheet*.png`
  contact sheets; output defaults to `E:\am\work\critic\critic_model.json`.

This is supervised learning on synthetic degradation labels from the
project's own keys, **not** reinforcement learning, **not** an emotion
classifier and **not** fine-tuning of the frozen ONNX generators. It does not
alter rendering; it scores images.

### 19.2 Measured training result

Trained on the five real keys (`sc_road`, `sc_station`, `sc_classroom`,
`sc_rooftop`, `rand_39861`), 24 samples/image = 120 samples, seed 7, 25 % held
out (90 train / 30 test), ridge alpha 1.0, logistic lr 0.5 / L2 0.01 / 400
epochs:

| Metric | Value |
|---|---|
| Ridge R² (held-out) | 0.9506 |
| Ridge MAE (held-out) | 0.0432 |
| Logistic accuracy (held-out) | 1.000 |
| Logistic log-loss (held-out) | 0.0802 |
| Train R² / accuracy | 0.9646 / 0.9778 |

Real-key scores with the saved model: all five pass; quality 1.000
(station, classroom), 0.889 (rooftop), 0.845 (road), 0.785 (random);
minimum pass probability 0.981. On every key the original outranks a
severity-0.85 composite-degraded copy. The saved JSON model lives at
`E:\am\work\critic\critic_model.json` (runtime artifact, not in git).

### 19.3 Test matrix expansion (176 → 269)

`engine/tools/cases_ml.py` registers 93 new named cases: **87 synthetic**
(features and edge cases, standardiser, ridge, logistic, each degradation,
composite degradation, dataset, CriticModel fit/predict/persistence,
validation and CLI) and **6 real** (saved model schema/metrics, all five
keys pass, degraded-key preference 5/5, feature importance, fresh training
on real keys R² 0.860, CLI scoring). `testcases.py`, `bench/harness.py` and
`bench/make_scripts.py` import the new module.

Measured 2027-01-01: `testcases.py` **236 passed / 0 failed in ~26 s**;
`testcases.py --real --json E:\am\work\tests\report_ml.json` **269 passed,
0 skipped, 0 failed in 164.2 s**. Report groups: 18 groups, including `ml`
93 pass (87 synthetic + 6 real). `bench/make_scripts.py` regenerated
`bench/scripts/` and `bench/manifest.json` to **269 scripts** (236 synthetic
+ 33 real). One full standalone round was then run: **round 0013 — 269
passed / 0 skipped / 0 failed in 386.5 s** (4 synthetic workers, real scripts
sequential), stored under `bench/runs/round_0013/`; the 11 earlier rounds
(1, 3–12) remain the historical 176-script results.

### 19.4 Document updates

| File | Change |
|---|---|
| `engine/anime_mind/learned.py` | new: features, degradations, standardiser, ridge, logistic, dataset, CriticModel |
| `engine/tools/critic.py` | new: train/report/score CLI |
| `engine/tools/cases_ml.py` | new: 93 ML cases (87 synthetic + 6 real) |
| `engine/anime_mind/__init__.py` | exports `learned` |
| `engine/tools/testcases.py`, `bench/harness.py`, `bench/make_scripts.py` | import `cases_ml`; 269-case header |
| `DATA.md` | critic model section, metrics, report paths, 269-case counts |
| `README.md`, `engine/README.md`, `project/README.md` | ML critic section, 269-case matrix, updated test commands |
| `bench/README.md` | 269-script bench, historical 176-script rounds labelled |
| `project/25_BUILD_LOG.md` | this §19 |

### 19.5 Unchanged / honest limits

No ONNX generator weights are updated; no emotion model, director critic,
reward model or RL loop exists; no training dataset beyond generated
degradations exists; system RAM is still unmeasured; the 176-script
historical bench rounds remain 176/176 and results are not rewritten.

## 20. Twenty additional ML test cases (289-case matrix, 2027-01-01)

Twenty new named cases were added to `engine/tools/cases_ml.py` (all
synthetic, no new model files needed), taking the matrix from 269 to **289
cases (256 synthetic + 33 real)** and the `ml` group from 93 to **113 cases
(107 synthetic + 6 real)**:

| Area | New cases |
|---|---|
| Ridge / logistic | MAE zero on exact fit; fit rejects mismatched X/y lengths (both learners); logistic predict agrees with 0.5 probability threshold |
| Standardizer | fit_transform equals fit then transform; to_dict stores finite equal-length mean/scale |
| Composite degradation | explicit ops match sequential degrade_image; unknown op rejected and severity clipped; single-kind dataset yields only none + that kind |
| CriticModel | default metadata marks composite set; explicit kinds marks composite False; JSON string round-trip keeps metrics; float and uint8 inputs score identically; report train+test = samples; one-class dataset rejected |
| Data loading / CLI | load_images returns RGB order and rejects unreadable path; CLI scores several images (list); CLI scores a directory (all images); CLI train is deterministic across two runs; CLI train persists custom hyperparameters (alpha/l2/lr/epochs/seed) |

Measured 2027-01-01: `testcases.py` synthetic **256 passed / 0 failed in ~34 s**;
`testcases.py --real --json E:\am\work\tests\report_ml2.json` **289 passed,
0 skipped, 0 failed in 182.0 s**. `bench/make_scripts.py` regenerated
`bench/scripts/` and `bench/manifest.json` to **289 scripts** (256 synthetic
+ 33 real). **Round 0014** ran the regenerated 289-script bench: **289 passed
/ 0 skipped / 0 failed in 415.0 s** (4 synthetic workers, real scripts
sequential), stored under `bench/runs/round_0014/`. Round 0013 remains the
stored 269-script result.

## 21. Twenty more ML test cases (309-case matrix) and fresh video renders (2027-01-01)

Twenty further synthetic ML cases were added to `engine/tools/cases_ml.py`
(no new model files needed), taking the matrix from 289 to **309 cases (276
synthetic + 33 real)** and `ml` from 113 to **133 cases (127 synthetic + 6
real)**:

| Area | New cases |
|---|---|
| Feature bounds | sharpness non-negative on noise; entropy in 0..1; dark/bright fractions valid and disjoint; saturation mean/std bounded; contrast in 0..1; warmth equals mean red minus blue; zeros image has zero edges/sharpness |
| Degradations | darken at severity 1 yields near-black; fade at severity 1 makes black white; brighten monotonic in severity; noise at severity 1 keeps shape/dtype/uint8 range; downscale keeps odd dimensions; half saturation lowers saturation without greying |
| Dataset labels/meta | labels equal 1 − severity; metadata kinds (`composite`/`none`) and severities valid |
| CriticModel / CLI | predict_features rejects wrong width; save twice writes identical bytes; feature_importance matches report; CLI report on corrupt model exits non-zero; CLI score --features returns 12 finite values |

Measured 2027-01-01: synthetic **276 passed / 0 failed in 37.9 s**;
`testcases.py --real --json E:\am\work\tests\report_ml3.json` **309 passed,
0 skipped, 0 failed in 174.32 s**. `bench/make_scripts.py` regenerated
`bench/scripts/` and `bench/manifest.json` to **309 scripts** (276 synthetic
+ 33 real).

Videos were re-rendered with the unchanged pipeline and keys:

- `engine/run_all.py` -> `E:\am\work\scene\scene.mp4`: 4 keys skipped,
  4/4 shots QC PASS (identity 0.00000/0.00000/0.00000/0.00087; flicker max
  ≤ 0.0087; exposed fill ≤ 0.0048), 19.50 s, 468 unique/written frames,
  render 250.59 s (0.535 s/frame, 1.87 fps, 0.08× realtime), whole command
  313.4 s, exit 0. sha256 `67c2b568f35545e0d8cbe32661a0c07c5c3a98153f9107de02e28b787d304bb1`
  (43,484,073 bytes) — bit-identical to the earlier render. Console:
  `E:\am\work\tests\run_all_ml3_console.txt`.
- `engine/scene.py --edit E:\am\work\random\scene.json --out E:\am\work\random\random.mp4 --qc`
  -> 5 plates, QC PASS (identity 0.00055, flicker 0.0023/0.0034, exposed
  0.0005), 4.00 s, 96 unique/written frames, render 49.06 s (0.511 s/frame,
  1.96 fps), sha256 `8057004db9752699b5418c6b4a535f426d7c495c0f69a2d94a3ef817ea595c04`
  (9,661,437 bytes). Console: `E:\am\work\tests\random_render_console.txt`.

The renders were slower than the earlier 133 s scene run (250.6 s render) on
the same machine with no code changes; per-frame cost varies with load, and
the output bytes are identical.

**Round 0015** ran the regenerated 309-script bench: **309 passed / 0 skipped
/ 0 failed in 402.4 s** (4 synthetic workers, real scripts sequential),
stored under `bench/runs/round_0015/`.

