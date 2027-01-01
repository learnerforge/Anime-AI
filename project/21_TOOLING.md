# 21 — Tooling and Setup (Windows, 6 GB)

Everything needed to get from a bare machine to the first ingested video and the first generated image. Commands are for Windows 10/11 with an NVIDIA driver already installed.

## 21.1 Preconditions (already verified on this machine)

```
Python 3.11.9        ✔
FFmpeg 9.1 full      ✔  (NVENC, libx264/5, whisper filter, libplacebo)
Git 2.56             ✔
CUDA driver 621.47   ✔  (CUDA UMD 13.5)
GPU 6 GB             ✔
E: 319 GB free       ✔
```

If Python is not on PATH, reinstall with "Add to PATH" checked. Do not use the Microsoft Store Python; it has path and permission quirks.

## 21.2 System settings that matter

1. **NVIDIA Control Panel → Manage 3D Settings → CUDA – Sysmem Fallback Policy → Prefer No Sysmem Fallback.**
   Without this, OOM silently becomes a 10× slowdown and you will spend days confused.
2. **Disable OneDrive sync on the project drive.** Syncing 60 GB of latents will destroy throughput.
3. **Enable long paths** (as admin):
   ```bat
   reg add "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled /t REG_DWORD /d 1 /f
   ```
4. **Add a Defender exclusion** for the project drive and the model cache. Real-time scanning of 6 GB safetensors files is painful.
5. **Power plan: High performance**, plugged in. On battery the GPU clocks down hard.
6. **Page file:** set to system-managed on E: with at least 32 GB if RAM is 16 GB.

## 21.3 Environment

```bat
mkdir E:\am
cd E:\am
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip wheel setuptools
```

Install PyTorch (CUDA 12.8 wheels, which work with the 621.x driver):

```bat
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 ^
  --index-url https://download.pytorch.org/whl/cu128
```

If that exact version is unavailable, use the current stable cu12x wheel set. Verify:

```bat
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected: `2.8.0 True NVIDIA GeForce RTX 3050 6GB Laptop GPU`.

> Note: the shell in this environment mangles inline quoted `python -c` commands. Put the check in a `.py` file if the inline form fails.

### Core packages

```bat
pip install ^
  numpy scipy pillow opencv-python scikit-image ^
  diffusers transformers accelerate safetensors peft ^
  bitsandbytes xformers ^
  opencv-contrib-python ^
  scenedetect[opencv] ^
  faster-whisper ^
  demucs soundfile librosa ^
  pandas pyarrow sqlite-utils ^
  pydantic rich typer tqdm ^
  onnxruntime-gpu ^
  imageio imageio-ffmpeg ^
  einops timm ^
  pyyaml python-dotenv
```

Optional / stage-specific:

```bat
pip install ultralytics            :: detectors, quick experiments
pip install insightface onnxruntime :: only if you build a face pipeline
pip install lpips                  :: perceptual metrics
pip install torchmetrics          :: FVD/FID plumbing
```

Avoid compiling `flash-attn`, `mmcv`, or `detectron2` from source on Windows unless a prebuilt wheel exists. If a component absolutely needs them (See-through's optional annotators), run it in WSL2 or skip that tier.

## 21.4 Environment variables

Create `E:\am\.env.bat`:

```bat
set PROJECT_ROOT=E:\am
set HF_HOME=E:\am\models\hf
set TORCH_HOME=E:\am\models\torch
set HF_HUB_ENABLE_HF_TRANSFER=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set PYTHONUTF8=1
set OMP_NUM_THREADS=8
```

Call it before every session: `call E:\am\.env.bat`.

## 21.5 ComfyUI vs diffusers

| Use | Tool |
|---|---|
| Exploring prompts, LoRAs, ControlNet combinations | **ComfyUI** |
| Production scripts, reproducibility, batch | **diffusers** |
| Video models (Wan/LTX) | ComfyUI (better memory management, GGUF nodes) |
| Training | kohya sd-scripts or a small diffusers loop |

Install ComfyUI separately and run it with `--lowvram`. Do not try to build production on a ComfyUI graph you cannot export; copy the winning settings into a diffusers script and keep the graph as documentation.

## 21.6 Disk budget

| Item | Size |
|---|---|
| Python env + torch | 8–12 GB |
| Core image models (SD1.5, SDXL anime, VAE) | 10–14 GB |
| ControlNet (SD1.5 + SDXL, 3 types) | 6–9 GB |
| IP-Adapter + image encoder | 3–4 GB |
| Depth (DA-V2 S/L, VDA) | 2–3 GB |
| See-through (NF4) | 8–14 GB (optional) |
| Whisper large-v3-turbo (ct2) | 1.6 GB |
| Demucs | 0.3 GB |
| TTS (IndexTTS-2 or Chatterbox) | 3–5 GB |
| Music (ACE-Step 1.5) | 6–10 GB |
| LLM planner (Qwen3-4B/8B Q4 GGUF) | 2.5–5 GB |
| Video (Wan2.2 5B Q5 + T5 + VAE) | 8–12 GB (optional) |
| **Total** | **55–90 GB** |

Plus data (`02_FEASIBILITY.md` §2.4): 190–280 GB for the pilot. E: has 319 GB. It fits, but only if you delete source video after extraction and do not hoard checkpoints.

**Start with the 12 GB core set**: SD1.5 anime, one SDXL anime checkpoint, VAE, one ControlNet, IP-Adapter, whisper, Demucs, RIFE, Real-ESRGAN. Add See-through, Wan and ACE-Step only when their phase starts.

## 21.7 Model download list (start here)

| Need | File | Where | Size |
|---|---|---|---|
| Fast image | AnythingV5 / AOM3 (SD1.5) | HF/Civitai | 2–4 GB |
| Quality image | Illustrious XL v2 or WAI | HF | 6.5 GB |
| VAE | sdxl-vae-fp16-fix | HF | 335 MB |
| Control | controlnet-lineart-sdxl, canny, depth | HF | 2.5 GB each |
| Identity | IP-Adapter SDXL + CLIP image encoder | HF | 3 GB |
| Interp | RIFE 4.x | GitHub releases | 50 MB |
| Upscale | realesr-animevideov3 | GitHub releases | 20 MB |
| Depth | Depth Anything V2 ViT-S/L | HF | 0.1/1.3 GB |
| Depth (temporal) | Video Depth Anything | HF | 0.4 GB |
| ASR | faster-whisper large-v3-turbo (ct2) | HF | 1.6 GB |
| Stems | htdemucs | torch hub | 0.3 GB |
| TTS | IndexTTS-2 or Chatterbox | GitHub/HF | 3–5 GB |
| Music | ACE-Step 1.5 (2B turbo) | GitHub/HF | 6–10 GB |
| Planner | Qwen3-4B-Instruct GGUF Q4 | HF | 2.5 GB |

Use `huggingface-cli download` (or `hf download` in newer CLIs) with `--local-dir E:\am\models\...`. Verify hashes where published.

## 21.8 Repo bootstrap

```bat
cd E:\am
git init anime-mind
cd anime-mind
mkdir data work models configs scripts docs
```

`.gitignore`:

```
models/
data/
work/
*.safetensors
*.ckpt
*.pt
*.gguf
*.mp4
*.wav
__pycache__/
.venv/
```

Commit code and docs; never commit data or weights. Back up the annotation manifests (Parquet/JSONL) somewhere off this disk — they are the irreplaceable part.

## 21.9 First smoke tests

### 1. Decode + scene detect

```bat
scenedetect -i sample.mp4 detect-adaptive list-scenes
```

### 2. One image

```python
# smoke_img.py
import torch
from diffusers import StableDiffusionPipeline
p = StableDiffusionPipeline.from_pretrained("models/sd15-anime", torch_dtype=torch.float16)
p.enable_model_cpu_offload()
p.enable_vae_slicing()
img = p("aoi_mind_char, 1girl, classroom, upper body, cel shading",
        num_inference_steps=20, guidance_scale=6).images[0]
img.save("work/smoke.png")
```

### 3. ASR

```bat
python -m faster_whisper sample.wav --model large-v3-turbo --compute_type int8
```

### 4. GPU + memory

```python
# smoke_mem.py
import torch
print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory/2**30)
x = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float16)
print("ok", x.mean().item(), torch.cuda.max_memory_allocated()/2**30)
```

If all four pass, the environment is sound.

## 21.10 Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `torch.cuda.is_available()` False | CPU wheel installed | reinstall cu12x wheel |
| Everything is 10× slower than benchmarks | sysmem fallback | disable in NVIDIA panel |
| CUDA OOM at batch 1 | model too big | quantise (GGUF/NF4), offload, tile VAE, reduce res |
| OOM only after 20 min | memory fragmentation | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Slow first generation, fast after | kernel autotune | normal |
| GPU idle but job slow | CPU dataloader / JPEG decode | increase workers, use NVDEC, resize on GPU |
| Random crashes under load | thermal / driver | limit power, update driver, check logs |
| `ffmpeg not found` from Python | PATH | set `imageio_ffmpeg` path or full exe path |
| Unicode/Japanese filenames break | codepage | `PYTHONUTF8=1`, ASCII paths |
| Hugging Face downloads stall | network | `HF_HUB_ENABLE_HF_TRANSFER=1`, retry, mirror |
| Disk full mid-training | latents | cache to a separate drive, prune old checkpoints |

## 21.11 Working habits that save weeks

1. **Short paths** (`E:\am\`). Windows path limits will bite a research repo eventually.
2. **Pin versions** in `requirements.lock`. "It worked last month" is not reproducible.
3. **One command per stage**, each idempotent with `.done` markers (`06_INGEST_PIPELINE.md` §6.8).
4. **Log everything to files**, not just the console. You will want the last run's numbers.
5. **Benchmark once a month** (image gen time, depth fps, whisper RTF) and write it down. Thermal drift is real.
6. **Keep the GPU free for one job at a time.** On 6 GB, concurrency is a myth.

## 21.12 Hardware notes

- 6 GB is enough for everything in the core path, at 640×360.
- If RAM is 16 GB, add a 32 GB swap file and expect offloading to be slow; keep batches at 1.
- A laptop cooling pad is not a joke; sustained renders will throttle a 85 W GPU within 20 minutes.
- If you upgrade anything, upgrade **RAM and storage first**, then GPU (`22_BUDGET.md`).

---

## Development test workflow — state at 2026-12-26

**Working state.** The environment that actually exists on the build machine
(not the plan):

- `E:\am\.venv` — Python 3.11.9 venv; `engine/requirements.txt` pins
  `numpy 2.4.6`, `opencv-headless 5.1.0.95`, `onnxruntime-directml 1.24.4`,
  `onnx 1.23.2`, `pillow 13.0.0`. Available ORT providers:
  `['DmlExecutionProvider', 'CPUExecutionProvider']`.
- **No PyTorch**, no `diffusers`, no `transformers` — custom `clip_bpe.py` and
  `sd15.py` run the raw ONNX graphs instead.
- `E:\am\models` — six model families, 1.60 GB total (depth 47.3 MB, Anything V5 int8
  text/UNet/VAE, ISNet 167.9 MB, SegFormer 7.6 MB, Real-ESRGAN 17.5 MB, RIFE
  21.6 MB; the VAE encoder adds another 137 MB and is unused).
- `E:\am\work` — `gen/` (four keys + `keys.json`), `random/` (random case),
  `scene4/` (19.5 s render + sheet + metrics), `tests/` (JSON reports).
- FFmpeg 9.1 must be on `PATH` for encoding and contact sheets.
- Environment quirks found: `pip.exe` and direct `powershell` are blocked;
  use `python -m pip` and drive APIs from small scripts because the shell
  strips quotes and `$_`; `findstr /C:` and inline ffmpeg filter graphs fail;
  quoted paths with spaces break in this shell — use relative paths with a
  fixed working directory or temp `.py` files. Large test files had to be
  written in chunks because of output limits.

**What verifies this document.**

- `cli`: `selftest.py` runs and passes 60 checks; `scene.py --help` exposes
  `--qc`, `--qc-samples`, `--no-matte`, `--no-upscale`, `--plates`,
  `--no-encode`; `keys.py --help`, `sheet.py --help`, `demo_still.py --help`
  exit cleanly; `testcases.py --list` reports 176 cases.
- `real-assets`: runtime DirectML + CPU providers reported by ORT, required
  model files present and sized, generated keys readable.
- The smoke suite can be run from a clean clone without models; the synthetic
  group `render` still needs FFmpeg on `PATH`.
- Not covered: installation from scratch (the venv was built by hand) and the
  unmeasured RAM size.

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
