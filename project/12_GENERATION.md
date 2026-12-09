# 12 — Generation Stack (6 GB)

This is the practical layer: which models, which settings, in which order, and how long each step takes on the target machine.

## 12.1 The ladder

```
candidates (cheap, low-res, many)
      ↓  pick 1
keys (quality, 640×360, 8–12 per shot)
      ↓  identity gate
layers (RGBA + depth)
      ↓
2.5D warp (12 fps)
      ↓
interpolate (24 fps)
      ↓
composite (atmosphere, grade)
      ↓
upscale (1280×720)
      ↓
encode
```

The governing principle: **spend GPU on decisions, not on pixels.** Generate four cheap candidates, choose with a critic, then spend quality passes on the one you keep.

## 12.2 Image models

| Model | Use | Resolution on 6 GB | Speed | Licence |
|---|---|---|---|---|
| **SD1.5 anime** (AnythingV5, AOM3, MeinaMix) | iteration, LoRA training, cheap keys | 512² | 4–7 s @ 20 steps | CreativeML OpenRAIL-M (per checkpoint) |
| **Illustrious XL v2** | final keyframes, best anime tag adherence | 640×360, 768×432 | 15–30 s @ 25 steps | OpenRAIL-M (verify) |
| **WAI-Illustrious** | stylistic variety | same | same | check model card |
| **SDXL-turbo / LCM-LoRA** | 4-step candidates | 640×360 | 3–6 s | OpenRAIL-M |
| **NoobAI-XL** | research only | — | — | **non-commercial — do not ship** |

Default: **SD1.5 for candidates and training, Illustrious for final keys at 640×360, upscale at the end.** Do not chase 1024 on this card; a 640×360 key upscaled with a good anime upscaler beats a struggling 1024 generation and costs a tenth of the time.

## 12.3 Control and identity

| Tool | Purpose | Note |
|---|---|---|
| **ControlNet lineart / canny** | hold the drawing's shape when re-rendering | essential for re-using a key at a new expression |
| **ControlNet depth** | keep 3D consistency from the proxy | pair with `09_DEPTH_MODEL.md` |
| **ControlNet openpose** | body pose from the proxy | DWPose for extraction |
| **IP-Adapter / reference-only** | pull identity from the reference sheet | use strength 0.5–0.75, not 1.0 |
| **Character LoRA** | identity + style | 0.7–0.95 weight |
| **ADetailer / face inpaint** | fix faces after a wide generation | cheap, effective, use selectively |

**Rule:** identity comes from LoRA + reference + palette lock, not from prompt adjectives. "blue eyes, long black hair" is not identity; it is a lottery.

## 12.4 VRAM settings that actually work on Windows

```bat
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set HF_HUB_ENABLE_HF_TRANSFER=1
```

NVIDIA Control Panel → Manage 3D Settings → CUDA – Sysmem Fallback Policy → **Prefer No Sysmem Fallback**. Accept OOMs; they are fast and debuggable. Silent 10× slowdowns are not.

For diffusers:

```python
pipe.enable_model_cpu_offload()          # or sequential, slower but smaller
pipe.enable_vae_tiling()
pipe.enable_vae_slicing()
pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead")  # optional, first call slow
```

For ComfyUI: `--lowvram --use-split-cross-attention` (or `--normalvram` with block swap nodes). Use ComfyUI to explore, then freeze the winning graph into a diffusers script for reproducible production. Exploration in a UI and production in code is the only combination that stays sane.

## 12.5 Candidate → refine protocol

For each shot:

```
1. 4 candidates @ 512², 6 steps, seed sweep        ~20 s total
2. Critic scores: identity, composition, emotion match, line quality
3. Pick best; if all below threshold, re-prompt (do not "try harder")
4. Refine chosen: 640×360, 25 steps, ControlNet + IP-Adapter + LoRA   ~20 s
5. Identity gate; if fail, one targeted retake
6. Accept
```

This is why 4 candidates are worth it: the marginal cost of a candidate is 5 s, and it removes the most common failure (a bad seed) without human intervention.

## 12.6 Shot-type recipes

| Shot type | Model | Steps | CFG | ControlNet | Notes |
|---|---|---|---|---|---|
| Establishing / wide | Illustrious | 28 | 6.0 | depth 0.4 | no character detail; paint the plate |
| Medium two-shot | Illustrious | 25 | 5.5 | lineart 0.35 + IP 0.6 | generate characters separately |
| Close-up dialogue | SD1.5 or Illustrious | 30 | 5.0 | lineart 0.5 + IP 0.7 | highest identity weight |
| Insert (hand, object) | SD1.5 | 20 | 6.5 | canny 0.6 | avoid faces entirely |
| Reaction (face only) | Illustrious | 30 | 5.0 | expression base + IP 0.8 | use the expression bank |
| Back view | SD1.5 | 20 | 6.0 | lineart 0.3 | LoRA handles this poorly; use the proxy |

Negative prompt (shared baseline):

```
lowres, worst quality, bad anatomy, bad hands, extra fingers, fused fingers,
text, watermark, signature, jpeg artifacts, blurry, sketch, monochrome,
3d, realistic, photorealistic, deformed face, extra eyes, mismatched eyes
```

Add per-shot negatives for known failure modes ("two heads", "extra arm", "floating").

## 12.7 Video generation: when and how

Video diffusion is **not** the primary path. It is used for:

1. a hero shot where 2.5D warp fails (complex camera, turning body),
2. a shot with dense organic motion (hair in wind, rain interaction),
3. a reference/previs to validate timing before committing.

| Model | Fit on 6 GB | Speed | Use |
|---|---|---|---|
| **Wan2.1 VACE 1.3B** | yes (~5.5 GB, 480p, 49 frames) | 5–15 min | pose/depth-conditioned animation — the most useful here |
| **Wan2.2 TI2V-5B** (Q5 GGUF) | yes with block-swap (8 GB native offload) | 8–25 min | 2–5 s image-to-video, best quality that still fits |
| **LTX-2 19B (4-bit)** | streams, very slow | 25–70 min | experiments only; audio+video joint is interesting for later |
| **AniSora V3** | no | — | cloud only |
| **AnimateDiff + LCM** | yes (~6 GB at 512, 16 frames) | 2–4 min | legacy; limited motion, but cheap |

**Rule of thumb:** if the shot can be done with layers, warp and holds, do not use video diffusion. Every video-diffusion shot costs 10–40× more and introduces temporal artefacts that cost another hour to fix.

## 12.8 Interpolation

| Step | Tool | Setting |
|---|---|---|
| 12 → 24 fps | RIFE 4.x | two-pass, `--exp 1`, keep 12 fps timing |
| 12 → 24 with holds | duplicate-on-twos | for intentional limited animation |
| Motion-heavy | FILM / AMT | better on large displacement, slower |

**Do not interpolate across cuts.** Split the shot at cut points first; interpolation will smear across a cut if you let it.

## 12.9 Upscaling

| Method | Use | Speed |
|---|---|---|
| Real-ESRGAN anime 4× (`realesr-animevideov3`) | final 2×/2.67× pass | 1–2 s/frame at 640×360 |
| SwinIR / HAT | stills and hero frames | slow, better |
| `lanczos` + light sharpen | previz only | instant |

Upscale **after** compositing, so fog and grain are applied at final resolution. Upscaling before compositing doubles the cost of every subsequent step.

## 12.10 The 12-second shot, end to end

Target: 3 cuts, 1–2 characters, one emotion transition, 640×360 → 1280×720.

| Step | GPU time | Notes |
|---|---|---|
| Candidates (4 per key, 10 keys) | 2 min | 6-step turbo |
| Final keys (10) | 4 min | 25 steps, control |
| Identity gate + 2 retakes | 2 min | |
| Depth (own model) | 1 min | 10 keys × 4-frame chunks |
| Layer decomposition | 3 min | only where needed |
| 2.5D warp (12 fps × 12 s) | 20 s | CPU/GPU composite |
| RIFE to 24 fps | 15 s | |
| Atmosphere + grade | 30 s | |
| Upscale 288 frames | 6 min | |
| Encode | 30 s | NVENC |
| **Total** | **~20 min** | with retakes |

That number is the whole argument for this architecture. One shot in twenty minutes means a 90-second scene in a day of iteration, which means you can actually *direct*.

## 12.11 Seeds, reproducibility, and retakes

- Every generation record stores: model, version hash, prompt, negative, seed, steps, cfg, control images and weights, LoRA names and weights.
- A shot is reproducible from its record alone. If it is not, you cannot debug it and you cannot re-render it at 720p later.
- Retakes change exactly one parameter. Changing three at once means you learn nothing.

## 12.12 Anti-patterns

| Don't | Why |
|---|---|
| Diffuse every frame | 20× cost, guaranteed boil |
| Put two characters in one prompt | identity soup |
| Generate at 1024 on 6 GB | OOM or 3× slower for marginal gain |
| Use img2img at high denoise for "consistency" | it redraws the character every time |
| Rely on the negative prompt for anatomy | it mostly does not work; compose around it |
| Upscale before compositing | doubles all downstream cost |
| Change five parameters in a retake | unlearnable |
| Use a non-commercial checkpoint for a released film | legal exposure, discovery later |
