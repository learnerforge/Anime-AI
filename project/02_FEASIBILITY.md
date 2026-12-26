# 02 — Feasibility Audit

This document exists to stop the project from dying of optimism. Every number below is either measured on this machine, derived from a published benchmark, or explicitly marked as an estimate. Where the estimate is uncertain, it is given as a range with the assumption stated.

## 2.1 The machine, measured

```
GPU        NVIDIA GeForce RTX 3050 Laptop GPU
VRAM       6144 MiB total, ~5.6 GiB usable after display/compositor
Driver     621.47, CUDA UMD 13.5
CPU        20 logical threads
Disk       C: 64 GB free, E: 319 GB free (project drive)
Python     3.11.9
FFmpeg     9.1-full (NVENC, libx264/5, whisper filter, libplacebo, vulkan)
OS         Windows, WDDM driver model
```

Two properties of this GPU matter more than its nameplate:

1. **6 GB is a hard wall.** Windows itself and the browser compositor take 100–600 MB. Anything that spills to shared system memory runs 5–20× slower — this is the single most common cause of "why is my 6 GB card unusable" complaints. Mitigation in `21_TOOLING.md`: set the NVIDIA driver's CUDA sysmem-fallback policy to *Prefer No Sysmem Fallback*, and accept OOM instead of silent slowdown.
2. **85 W power cap, laptop thermals.** Sustained throughput is roughly 70–80% of a short burst. Any estimate based on a 10-second benchmark will be optimistic by 20–30%. Plan for 12-hour unattended jobs, not 3-hour ones.

## 2.2 VRAM budget: what actually fits

Rough fp16 weight sizes and the practical ceiling on a 6 GB card after ~700 MB of context/workspace overhead.

| Workload | Weights | Peak VRAM (practical) | Verdict on 6 GB |
|---|---|---|---|
| SD 1.5 / anime SD1.5 UNet + VAE | 1.1 GB | ~3.4 GB @ 512² | Fits comfortably |
| SDXL / Illustrious UNet (fp16) + VAE + TE | 2.6 + 0.3 + 1.4 GB | ~5.6 GB @ 640×360 | Fits; sequential TE offload required |
| SDXL @ 1024² | same | 7–8 GB | **Does not fit** without block-swap/offload |
| Wan2.2 TI2V-5B (Q5 GGUF) | 3.8 GB | ~6.5 GB @ 480p, 33 frames | Fits with block-swap; slow |
| Wan2.1 VACE 1.3B (fp16) | 2.7 GB | ~5.5 GB @ 480p | Fits, borderline |
| Wan2.1 T2V-1.3B | 2.7 GB | 8.19 GB documented for 480p | Offload needed |
| LTX-2 19B (4-bit) | ~11 GB | streams | Runs via block-swap; very slow |
| AniSora V3 (Wan-based, large) | 14B class | 20+ GB | **Not local**; cloud only |
| Video Depth Anything ViT-S | 0.09 GB | ~1.5 GB | Easy |
| Depth Anything V2 ViT-L | 1.3 GB | ~3 GB | Fits |
| VGGT (1B) | ~4 GB | 6–8 GB | Marginal, tiny input only |
| SAM 2.1 small | 0.18 GB | ~2 GB | Fits |
| See-through (NF4, 1024–1280) | ~4 GB | 8 GB documented | Marginal; lower res + blockswap |
| Hunyuan3D 2.5 shape-only | — | 6 GB documented | Fits (slow) |
| IndexTTS-2 / Chatterbox | ~2 GB | ~3 GB | Fits |
| Qwen3-8B (Q4 GGUF) for planning | 5 GB | 5.5 GB | Fits, slow (~5–10 tok/s) |
| Qwen3-4B (Q4) | 2.5 GB | 3.2 GB | Comfortable |
| ACE-Step 1.5 (2B turbo, INT8) | ~2 GB | <4 GB documented | Fits |

**Design consequence:** the entire generation stack must be built around models that fit at **≤640×360** or that can be **block-swapped**. Anything requiring 12 GB+ (AniSora large, Wan 14B, LTX-2 at usable speed) is a cloud/rental operation, not a local one. This is reflected in every later document.

## 2.3 Throughput: measured-class estimates

Assumptions stated so you can correct them after your first benchmark run. All at 6 GB, Windows, no thermal throttling, batch 1.

### Ingestion (CPU + NVENC/NVDEC)

| Step | Per minute of 1080p source | Notes |
|---|---|---|
| Demux + decode (NVDEC) | 2–4 s | `-hwaccel cuda` |
| Shot detection (PySceneDetect content detector) | 4–8 s | decode-bound |
| Keyframe extraction @ 1 fps, JPEG q92 | 3–6 s | 60 frames/min |
| Optical flow (RAFT-small / DIS) @ 1 fps | 20–40 s | CPU-heavy; use DIS at half-res |
| Whisper large-v3-turbo (faster-whisper int8, GPU) | 6–12 s | near real-time × 5 |
| Demucs separation (CPU or GPU) | 20–60 s | enables clean dialogue/music |
| **Total** | **~60–120 s per minute of footage** | i.e. roughly 1:1 with wall clock |

### Understanding (GPU)

| Step | Rate on this GPU (est.) |
|---|---|
| Anime face detect + 28 landmarks (HRNetV2-W18) | 25–60 fps @ 640×360 |
| Character segmentation (isnet-anime, 1024) | 10–20 fps |
| Depth (Video Depth Anything ViT-S, 512×288) | 8–15 fps |
| Depth (Depth Anything V2 ViT-L, 518) | 2–4 fps |
| VLM captioning (Qwen3-VL 4B Q4, ~200 tokens) | 1.5–4 s per keyframe |
| Pose (DWPose) | 15–30 fps |

**Annotation is the bottleneck, not inference.** At 1 fps keyframes, one hour of anime = 3,600 frames. At 2 s/frame for VLM captioning that is 2 hours of GPU per hour of footage, before a human touches it.

### Generation

| Task | Time on this GPU | Notes |
|---|---|---|
| SDXL-turbo 4-step, 640×360 | 3–6 s | 6 GB, LCM/Turbo schedule |
| SDXL 25-step, 640×360 | 15–30 s | quality keys |
| SD1.5 20-step, 512×512 | 4–7 s | cheapest iteration |
| Real-ESRGAN 2× on 640×360 → 1280×720 | 1.0–2.0 s/frame | 288 frames ≈ 5–10 min |
| RIFE 12→24 fps on 640×360 | 0.05–0.12 s/frame | negligible |
| Wan2.2 TI2V-5B Q5, 480p, 33 frames (~2 s @16fps) | 8–25 min | block-swap; first run longer |
| Wan2.1 VACE 1.3B, 480p, 49 frames | 5–15 min | depth/pose-conditioned |
| LTX-2 19B 4-bit, 512p, 121 frames | 25–70 min | streaming; experimental here |
| ACE-Step 1.5, 30 s music cue | 20–60 s | INT8, LM off |
| IndexTTS-2, 20 s line | 3–8 s | AR + diffusion vocoder |

**The critical number:** a video-diffusion model costs 8–70 minutes per 2–5 seconds of footage. A keyframe+2.5D pipeline costs **~4–8 minutes of raw GPU compute for a 12-second shot** at 640×360 (≈30 keys, plus interpolation, upscale and composite) — roughly **20 minutes wall-clock including retakes and review**. That is still a 15–40× difference per second of footage, and the artefact difference (no boil) matters more than the speed. This is why `01_VISION.md` bets on layered keyframes.

### Training

| Model | Params trainable | Config | Est. time |
|---|---|---|---|
| SD1.5 character LoRA, rank 16 | 1.5 M | 512², bs1, grad-ckpt, cached latents | 35–60 min / 1.5k steps |
| SDXL character LoRA, rank 16 | 3 M | 640², bs1, 8-bit Adam, block-swap | 2–4 h / 1.2k steps |
| Anime depth model (DINOv2-S frozen + DPT + temporal) | ~16 M trainable | 512×288, bs4, AMP | 7–12 h / 40k steps |
| Emotion critic (frozen ViT-B/16 + temporal + heads) | ~25 M trainable (86 M total) | 224², bs8 clips, AMP | 3–6 h / 8k steps |
| Preference/reward head (CLIP-L or ViT-L features frozen) | ~5 M | 224², pairs | 2–5 h |
| Full SDXL UNet fine-tune | 2.6 B | — | **Not on this machine** |
| Video diffusion fine-tune | 5–19 B | — | **Not on this machine** |

**Design consequence:** "training your own model" here means *depth model, emotion critic, identity adapters, and a preference head* — all in the 5–25 M trainable-parameter range (frozen backbones). Anything billion-parameter is inference-only or rented. `15_TRAINING.md` gives the exact recipes.

## 2.4 Storage math

| Asset | Size (est.) |
|---|---|
| 1 h anime, 1080p H.264 CRF 20 | 1.5–3 GB |
| 1 h anime, remuxed lossless-ish (FFV1/ProRes) | 20–60 GB — **do not do this for the pilot** |
| 1 h keyframes @ 1 fps, 1280×720 JPEG q92 | ~0.4–0.6 GB |
| 1 h of depth maps, uint16 PNG 640×360 | ~0.3 GB |
| 1 h of RGBA layer stacks (2–4 layers, PNG) | 1.5–4 GB |
| 1 h audio stems (48 kHz, 24-bit) | ~0.6 GB |
| Metadata / annotations (Parquet + JSONL) | < 50 MB per 100 h |
| SDXL latent cache, 512², fp16 | ~65 KB/image |

Free space is 319 GB on E:. A realistic pilot budget:

```
Source footage (40 h @ 1080p)          60–100 GB
Keyframes (40 h @ 1 fps)               20–25 GB
Depth + layers (subset, 8 h)           12–20 GB
Audio stems                             5 GB
Model weights (the actual killer)       45–70 GB
Generated outputs + checkpoints         25–40 GB
Working scratch                         20 GB
------------------------------------------------
Total                                 190–280 GB
```

**Verdict: fits, tightly.** Do not hoard source video. Keep the pilot at 40–60 hours maximum, and delete source files after extracting keyframes, layers, depth, audio and hashes — but *keep the manifest*, because provenance is non-negotiable (`05_DATA_STRATEGY.md`).

## 2.5 Film economics

A 30-minute film at 24 fps is **43,200 frames**. Shot-based, at 7–12 s per shot, that is **150–250 shots**.

| Cost element | Per shot | 200 shots |
|---|---|---|
| Keyframe generation (30 keys, 2 retakes) | 8 min GPU | 27 h |
| 2.5D warp + interpolation + composite | 3 min GPU | 10 h |
| Depth + layer inference | 5 min GPU | 17 h |
| Upscale to 720p | 8 min GPU | 27 h |
| TTS + lip sync + mix | 6 min | 20 h |
| **Subtotal machine time** | **~30 min** | **~100 h** |
| Human review and rejection rate (60% rejection at v1) | 45 min/shot | 150 h |
| Re-render after rejection | ×1.6 of machine time | +60 h |

**Honest total for a first 30-minute film: 300–500 hours of machine time and 150–300 hours of human time**, assuming the pipeline works. Development of the pipeline itself is 6–18 months of part-time work. That is the real answer to "how long to make a movie".

Cloud comparison (verify prices at use): renting a 4090 for the 300 GPU-hours costs roughly $100–200 at 2026 spot rates, which is *cheaper than upgrading hardware* if the pipeline is already correct. Local is for development and iteration; rent for final renders if needed (`22_BUDGET.md`).

## 2.6 Three verdicts

### Feasible now, on this laptop

- Ingesting and structuring anime (shots, frames, audio, dialogue, characters, layers) at 40–100 h of footage per week.
- Training the **anime depth model** (~16 M trainable) — this is the strongest "own model" deliverable on 6 GB.
- Training a **character LoRA** per identity and an **emotion critic**.
- 2.5D reconstruction, parallax camera, fog/dust compositing.
- 12-second shots at 640×360 → 720p, 24 fps, with stable identity.
- TTS, lip sync, music, mixing entirely locally.

### Feasible with grind (weeks per unit)

- 60–90 s scenes with 4–6 shots and reliable continuity.
- Per-shot preference ranking and automatic rejection loops.
- A 5-minute sequence with a real emotional arc.
- A 30-minute film — *eventually*, at roughly 5–15 finished seconds per working day once the pipeline is mature.

### Not feasible here

- Training a video foundation model, even a small one, to a useful standard.
- AniSora V3 / Wan 14B / LTX-2 at interactive speed.
- 1080p native generation (upscale instead).
- Real-time preview at 24 fps.
- Anything requiring >12 GB in a single pass.
- More than one concurrent GPU job (no headroom for parallel pipelines).

## 2.7 Upgrade path, if and only if the pipeline works

Buy hardware **after** you have a working 12-second shot, not before.

| Upgrade | Unlocks | Approx. price (verify) |
|---|---|---|
| 32 GB system RAM (if currently 16) | Offloading, bigger dataloaders, no swap death | ₹6–12k |
| 1 TB NVMe | Stops the disk being the bottleneck for 4-layer datasets | ₹6–10k |
| Used RTX 3060 12 GB | SDXL LoRA training at 1024, See-through at full res | ₹22–28k |
| RTX 4060 Ti 16 GB | Wan2.2 5B at speed, VACE 14B quantised, real video iteration | ₹40–48k |
| Used RTX 3090 24 GB | AniSora-class local inference, 1024p training, LTX-2 fp8 | ₹55–75k |
| Cloud 4090/A100 hours | Final renders, one-off big runs | $0.3–2.0/h |

RAM was not measurable via the shell in this environment (WMI was unavailable). **Confirm it with Task Manager before starting** — if it is 16 GB, the pipeline still works but offloading will thrash and you must keep batches at 1.

## 2.8 The feasibility sentence

> On this machine you can build a system that *understands* anime and *produces* a convincing 10–20 second emotional shot, and you can train your own anime depth model and character/emotion models to support it. You cannot, on this machine, produce a 30-minute film in a month — and no hardware purchase changes that, because the binding constraint is the pipeline, not the GPU.

---

## Development test workflow — state at 2026-12-26

**Working state.** The throughput numbers that this document estimated are now
measured for the implemented pipeline on the same machine: key generation
**43–62 s** per 768×448 key at 26 steps (1.6–2.7 s per UNet step, int8 ONNX on
DirectML); shot build (upscale + depth + matte + SegFormer + plates)
**2.3–3.0 s** fresh (6.1 s on the random case); compositing **0.181 s/frame**
for the 19.5 s, 1280×720, 24 fps four-shot scene (468 unique frames in 84.8 s,
0.23× realtime) and 0.231 s/frame on the random 4 s single shot. Depth runs
0.34–0.66 s warm; ISNet ~0.2 s per key; RIFE ~1 s/frame (unused). Still
**unmeasured**: system RAM, and every number in the ingest/training sections —
neither pipeline exists in code.

**What verifies this document.**

- `real-models` times 1-step SD sampling at 64×64 (0.5–1.4 s per call),
  depth input (518×882 for a 768×448 key), RIFE at 64×64, and the Real-ESRGAN
  tile-vs-whole comparison.
- `real-pipeline` builds three real shots (rooftop semantic, rooftop
  `--no-matte`, road depth-band) plus an environment key and runs QC on each.
- `render` and `scene` run synthetic 0.5 s shots and two-shot scenes at small
  sizes to keep the fast suite fast; they verify throughput accounting
  (`render_s`, `s_per_frame`, `realtime_x`) rather than absolute speed.
- `cli` verifies `selftest.py` (60 checks) and the command-line entry points.
- Not covered: any ingest or training throughput figure, because neither
  exists yet.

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
