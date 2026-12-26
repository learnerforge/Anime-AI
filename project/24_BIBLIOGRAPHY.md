# 24 — Bibliography and Reading List

References grouped by the part of the project they inform. Each entry states **why it matters here**, not just what it is.

> **Verification note.** Model, dataset and licence details change monthly, and several links in this space rot within a year. Treat every licence statement in this project as *check-at-download-time*. Where an exact identifier (arXiv number, version) was uncertain at writing time, the entry is given as a searchable title rather than a guessed ID. Verify before you rely on it.

---

## 1. Foundational — how anime actually works

These are not optional background. Every design decision in `08_EMOTION_MODEL.md`, `10_WORLD_3D.md` and `13_DIRECTOR.md` traces to one of them.

- **Richard Williams, *The Animator's Survival Kit* (2001).** Timing, spacing, holds, anticipation, "moving hold". The vocabulary of performance curves.
- **Harold Whitaker & John Halas, *Timing for Animation* (1981, rev. 2009).** Frame-level timing tables; the source of most "on twos / on threes" reasoning.
- **Walter Murch, *In the Blink of an Eye* (1995, rev. 2001).** Why cuts work, and the emotional logic of the cut. Underpins `13_DIRECTOR.md` §13.3.
- **Scott McCloud, *Understanding Comics* (1993).** Panel grammar, closure, the gutter — the manga antecedent of anime shot grammar.
- **Thomas LaMarre, *The Anime Machine: A Media Theory of Animation* (2009).** The compositing/layer logic of anime, and the "animetic machine". Directly relevant to the layer-stack thesis.
- **Stefan Riekeles, *Anime Architecture* (2020).** Background art as a designed, layered space. The best argument that anime environments are already 2.5D.
- **Kōji Yamamura / various, *Animation and the Avant-Garde* essays.** Limited animation as language rather than limitation.

**Why:** the project's central bet — that emotion lives in timing, restraint and stillness — is not an AI claim. It is a well-documented craft claim. Cite these when someone asks why you are not diffusing every frame.

---

## 2. Anime datasets

- **Sakuga-42M** — 42 M keyframes, ~142 k videos, with tags, captions and taxonomies. Licence: **CC BY-NC-SA 4.0, academic use only.** *Use:* shot/style analysis, depth-model style diversity; **never** in shipped weights. `05_DATA_STRATEGY.md` §5.3
- **AnimeShooter** — ~6.6 M shot-level rows with story units, character references and narrative captions; YouTube-derived. *Use:* schema and metric design; rights unresolved, never shipped.
- **AniSora-1k / AniSora benchmark** — curated anime clips for video-generation benchmarking. *Use:* benchmark only.
- **AnimeCeleb** — 3D-annotated anime characters. *Use:* identity/3D research.
- **Manga109** — annotated manga pages (contact the authors for access). *Use:* line-art priors, panel grammar.
- **Danbooru-derived tag corpora** — *Use:* tag vocabulary only. Images are artist-copyrighted; site ToS restricts bulk use.
- **AoT anime image dataset** (≈4 k curated images with character/scene/emotion labels). *Use:* emotion-cue validation.
- **Anime face sets (hysts/anime-face-detector, AnimeFaces-50, etc.)** — *Use:* face detection, landmark and identity research.

**Why:** none of these give you emotion-labelled *performances*. That is the gap the project fills by construction (`05_DATA_STRATEGY.md` §5.1).

---

## 3. Emotion and affect

- **EmoVid** — emotionally annotated video including animated content; multimodal labels. *Use:* label-taxonomy design and critic pretraining (Tier B).
- **AffectNet** (Mollahosseini et al., 2017) — large facial-expression dataset (photos). *Use:* cue vocabulary, not anime style.
- **FER+** (Barsoum et al., 2016) — cleaned FER labels. *Use:* baseline comparison.
- **RAVDESS** (Livingstone & Russo, 2018) — acted emotional speech. *Use:* prosody→emotion mapping.
- **CREMA-D** (Cao et al., 2014) — emotional speech corpus. *Use:* same.
- **IEMOCAP** (Busso et al., 2008) — dyadic emotional interaction. *Use:* transition and turn-taking priors.
- **Ekman & Friesen, FACS (Facial Action Coding System).** *Use:* the idea of decomposing expression into observable units — the model for the cue vocabulary, even though we do not use FACS codes directly.
- **Reported 2026 anime/manga facial-expression-recognition studies (≈3 k balanced faces, 6 classes).** *Use:* a baseline for what frame-level anime emotion classification can achieve. Verify the specific paper before citing numbers.

**Why:** the literature gives you *categories* and *frame-level classifiers*. Neither is a performance model. The project's contribution is the time-structured, suppression-aware representation (`08_EMOTION_MODEL.md` §8.2).

---

## 4. Depth estimation

- **Depth Anything V2** (Yang et al., 2024). Strong monocular relative depth; small variants are Apache-2.0. *Use:* teacher, fallback, and the baseline the project's depth model must beat.
- **Video Depth Anything (VDA)** (CVPR 2025). Temporally consistent video depth. *Use:* teacher for temporal targets; fallback.
- **Marigold** (Ke et al., CVPR 2024). Diffusion-based depth; high quality, slow. *Use:* teacher; See-through ships an anime-finetuned variant.
- **See-through** (Apache-2.0; reported SIGGRAPH 2026). Anime layer decomposition + anime-tuned depth; runs at 8 GB with NF4/blockswap. *Use:* layer extraction, teacher, and a strong comparator.
- **DINOv2** (Oquab et al., 2023). Self-supervised backbone; excellent frozen features. *Use:* the frozen trunk of `TOON-DEPTH`.
- **DPT** (Ranftl et al., 2021). Dense-prediction transformer decoder. *Use:* the decoder design.
- **MiDaS** (Ranftl et al., 2020). The relative-depth lineage behind most of the above.
- **VGGT** (2025). Feed-forward multi-view geometry. *Use:* reference for multi-frame consistency; not on the critical path at 6 GB.
- **RAFT** (Teed & Deng, 2020). Optical flow. *Use:* the temporal consistency loss and the boil test.

**Why:** every one of these fails in a specific, documented way on cel-shaded line art (`09_DEPTH_MODEL.md` §9.1). The project's model is defined by which of those failures it fixes, and by the ordinal objective none of them have.

---

## 5. Image and video generation

- **Latent Diffusion / Stable Diffusion** (Rombach et al., 2022); **SDXL** (Podell et al., 2023). The base image stack.
- **ControlNet** (Zhang et al., 2023). Structural conditioning (lineart, depth, pose). Essential for re-using keys.
- **IP-Adapter** (Ye et al., 2023). Image-prompt identity conditioning.
- **LoRA** (Hu et al., 2021). Low-rank adapters; the identity mechanism.
- **Illustrious XL / WAI-Illustrious** — SDXL anime checkpoints (OpenRAIL-M, verify per card). *Use:* final keyframes.
- **NoobAI-XL** — strong anime checkpoint, **non-commercial licence**. Research only; never in a shipped chain.
- **Wan2.1 / Wan2.2** (Alibaba, Apache-2.0). Open video models; **Wan2.2 TI2V-5B** fits 8 GB with offload, **Wan2.1 VACE 1.3B** fits ~6 GB and is the most useful controllable video tool here.
- **LTX-2** (Lightricks, community licence). 19B video model; 4-bit ≈ 11 GB. Experiments only.
- **AniSora V3 / V3.1 / V3.2** (Apache-2.0 for V3/V3.1; V3.2 on Wan2.2). Anime video generation; does not fit 6 GB.
- **AnimateDiff** (Guo et al., 2023) + LCM. Legacy low-VRAM motion; limited but cheap.
- **CharaConsist / FreeStory** — identity-consistent character and story generation work. *Use:* reference for how others attempt cross-shot consistency, and why layer compositing is more reliable.
- **Hunyuan3D 2.5 / TripoSR** — image-to-3D. *Use:* character proxies at difficult angles (shape-only fits ~6 GB).
- **Real-ESRGAN** (Wang et al., 2021) and the anime video variant. *Use:* final upscale.
- **RIFE** (Huang et al., 2022; Practical-RIFE 2022). Frame interpolation. *Use:* 12 → 24 fps.
- **LaMa** (Suvorov et al., 2021). Inpainting. *Use:* last-resort disocclusion fill, then blurred so it is not read as detail.

**Why:** the project borrows every pixel generator and trains none of them. The list is the justification for `15_TRAINING.md` §15.1's rule: train decisions, borrow rendering.

---

## 6. Identity and character consistency

- **ArcFace** (Deng et al., 2019). Margin-based identity embedding. *Use:* the optional dedicated identity embedder.
- **InsightFace** — production face pipeline (detection, landmarks, embedding).
- **hysts/anime-face-detector** — anime face detection with 28 landmarks, HRNetV2-based. *Use:* alignment for the identity gate and shot-scale classification.
- **CharaConsist** — character-consistent generation across poses/angles. *Use:* comparator.
- **DWPose / OpenPose** — pose extraction. *Use:* ControlNet pose conditions from the proxy.

**Why:** identity drift is the failure viewers never forgive (`11_CHARACTER_SYSTEM.md` §11.1). The gate + expression bank + proxy are the three defences, and each has a literature basis.

---

## 7. Audio

- **Whisper** (Radford et al., 2022) and **faster-whisper** (CTranslate2). ASR with word timestamps. *Use:* dialogue transcription and word-level timing.
- **Demucs / HTDemucs** (Défossez, 2021; Rouard et al., 2023). Music source separation. *Use:* isolating dialogue before VAD and TTS analysis.
- **IndexTTS-2** (2025). Zero-shot TTS with separate emotion and timbre control. *Use:* primary voice engine.
- **Chatterbox** (Resemble AI, MIT). Emotion-exaggeration TTS. *Use:* fallback; pin a version (upstream research retired as of 2026).
- **Kokoro** (Apache-2.0). Lightweight TTS. *Use:* fast drafts and narration.
- **XTTS v2** (Coqui, CPML — **non-commercial**). *Use:* evaluation only; never shipped.
- **ACE-Step 1.5** (MIT). Music generation; 2B turbo runs < 4 GB INT8. *Use:* primary score generation.
- **Stable Audio Open** (Stability community licence). Textures, ambience, drones.
- **MusicGen** (Meta; weights CC-BY-NC). Research only.
- **MUSDB18 / MoisesDB** — separation benchmarks. **FMA** — CC-licensed music. **Freesound** — CC0/CC-BY SFX.
- **EBU R128 / ITU-R BS.1770** — loudness standards (−16 LUFS web, −23 LUFS broadcast). *Use:* `14_AUDIO.md` §14.7.
- **MuseTalk / LatentSync** — video lip-sync. *Use:* hero close-ups only, on a crop; they destroy line art if run over a full shot.

**Why:** audio is the cheapest quality win (`14_AUDIO.md` §14.11), and every tool listed fits the machine.

---

## 8. Evaluation

- **VBench / VBench-2.0** — video-generation quality dimensions (subject consistency, motion smoothness, aesthetic, etc.). *Use:* the vocabulary for E1–E15.
- **FVD** (Unterthiner et al., 2018) — Fréchet Video Distance. *Use:* distributional comparison only; not a per-shot gate.
- **LPIPS** (Zhang et al., 2018) — perceptual similarity. *Use:* reconstruction residual in the inverse-rendering loop.
- **CLIP** (Radford et al., 2021) — prompt-adherence and aesthetic scoring features.
- **Cohen's κ** — inter-annotator agreement. *Use:* the filter that decides which label fields survive (`07_ANNOTATION_SCHEMA.md` §7.14).

**Why:** the project's gates are human-first and mechanical-second for a reason (`16_EVALUATION.md` §16.12). These metrics are the mechanical half.

---

## 9. Systems, training and tooling

- **bitsandbytes** — 8-bit optimizers and NF4 quantisation. *Use:* fitting adapters and See-through on 6 GB.
- **PyTorch** (Paszke et al., 2019) — the runtime.
- **Hugging Face diffusers / transformers / peft / accelerate** — model plumbing.
- **kohya sd-scripts** — LoRA training (SD1.5 and SDXL paths).
- **ComfyUI** — graph exploration; the source of the settings that get frozen into scripts.
- **PySceneDetect** — content-aware shot detection.
- **TransNetV2** (Souček & Lokoč, 2020) — learned shot-boundary detection; the second opinion for hard shows.
- **FFmpeg** — decode, normalise, extract, encode (NVENC).
- **SQLite (WAL mode) + Parquet** — the state store and the training manifest. Chosen deliberately over Postgres for a 40-hour corpus (`04_ARCHITECTURE.md` §4.5).
- **Blender (EEVEE)** — volumetric fog and hero-shot lighting; also the synthetic renderer option.
- **Godot 4** — real-time previs and camera blocking.

**Why:** `21_TOOLING.md` exists because on Windows + 6 GB, the toolchain is where most weeks are lost.

---

## 10. Background on AI anime and the debate

- **AniSora / open anime video work** — the current public state of anime video generation, and its identity/consistency limits.
- **See-through** — the strongest public attempt at anime layer decomposition; the closest thing to a direct competitor for `09_DEPTH_MODEL.md`.
- **Sakuga-42M paper** — the largest public anime corpus and its stated academic-use framing.
- **Industry commentary on generative animation and in-betweening labour** — read at least one piece from an animators' union or professional body. It is the honest counterweight to the technical optimism, and `20_LEGAL_ETHICS.md` §20.10 is written against it.

**Why:** a project that claims to be "emotion-first" should be able to articulate who it affects. The technical bibliography is incomplete without this section.

---

## 11. Standards and specifications worth bookmarking

| Item | Relevance |
|---|---|
| **CreativeML OpenRAIL-M** | Licence of SDXL/Illustrious; use-based restrictions |
| **Apache-2.0** | Wan, See-through, Depth Anything (small), ACE-Step, Kokoro |
| **CC BY-NC-SA 4.0** | Sakuga-42M; academic-only, share-alike |
| **LTX-2 Community Licence** | Read before shipping any LTX output |
| **EU DSM Directive Art. 4** | TDM opt-out regime (`20_LEGAL_ETHICS.md` §20.2) |
| **EBU R128** | Loudness targets |
| **ITU-R BS.1770** | True-peak / loudness measurement |
| **W3C WCAG (captions)** | If the film is published with dialogue |

---

## 12. How to read this list efficiently

If you have one week before starting:

1. **Williams, *The Animator's Survival Kit*** — skim the timing and walk-cycle chapters. This changes how you write the performance curves.
2. **Depth Anything V2 + VDA papers** — abstract, method, limitations. You need to know exactly what the teachers get wrong.
3. **`09_DEPTH_MODEL.md` and `08_EMOTION_MODEL.md` in this folder** — they are the two novel bets.
4. **One industry piece on animation labour** — so the ethics section is not theoretical.

Everything else can wait until the phase that needs it. A bibliography read cover-to-cover is procrastination with a citation.

---

## 13. Gaps in the literature (i.e. where this project contributes)

Stated plainly, because it defines what is worth publishing:

1. **No public model represents emotion as intensity × suppression × transition with an explicit leakage channel.** Everything is either a 7-way classifier or an emote-maximising generator.
2. **No public anime depth model optimises for *layer ordinality* and *parallax plausibility*.** They optimise photometric depth error, which is the wrong objective for compositing.
3. **No public pipeline separates "what the shot means" from "how the pixels are made" with a diagnosed retake loop** for anime.
4. **No public work reports a human *restraint test*** for generated performance. That single test is a contribution in itself.
5. **No public synthetic 2.5D anime corpus ships exact depth + camera + expression + timing labels** at the scale described in `05_DATA_STRATEGY.md` §5.4.

Any one of these is a paper. Together they are a system, and the system is the point.

---

## Development test workflow — state at 2026-12-26

**Working state.** The sources this document cites that are actually installed
as ONNX models and exercised by the runtime (all under `E:\am\models`,
downloaded from Hugging Face):

| Role | Source | Format / size | Licence |
|---|---|---|---|
| Monocular depth | `onnx-community/depth-anything-v2-small` (Depth Anything V2 Small) | fp16 ONNX, 47.3 MB | Apache-2.0 |
| Keyframe generation | Anything V5 int8 ONNX (`latentdivergence/anything-v5-int8-onnx`) | text encoder + UNet + VAE decoder (+ unused encoder) | CreativeML OpenRAIL-M |
| Character matte | `skytnt/anime-seg` → `isnetis.onnx` | 167.9 MB, BGR input | Apache-2.0 |
| Semantic regions | `Xenova/segformer-b0-finetuned-ade-512-512` (weights from `nvidia/segformer-b0-finetuned-ade-512-512`) | fp16 ONNX, 7.6 MB | HF licence field empty — confirm before shipping |
| Upscaler | `RekluzLabs/realesrgan_anime6b.onnx` (Real-ESRGAN anime 6B x4) | 17.5 MB | BSD-3-Clause |
| Frame interpolation | `t9749/rife-4.25-lite-onnx` | 21.6 MB | MIT |

No dataset listed in this bibliography has been downloaded or ingested; no
training has been run (Smart App Control blocks PyTorch on this machine). The
references for TOON-DEPTH, the emotion critic, the director and the audio
stack are therefore cited for the plan only.

**What verifies this document.**

- `real-assets`: all eight required ONNX graphs are present and sized
  (475.1 MB), runtime providers are DirectML + CPU, the four keys and their
  manifest exist, and the tokenizer files come from the Anything V5 export.
- `real-models` / `real-pipeline`: each installed model is run and its output
  checked (depth bounds/determinism, SD1.5 text/1-step/CFG, Real-ESRGAN tiling,
  RIFE identity/interpolation, ISNet coverage and leak, SegFormer labels).
- The exact measured behaviours and fixes are in `25_BUILD_LOG.md` §15–16.
- Not covered: licence audit of the citations or any dataset licensing — a
  human review step.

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
