# Anime-AI → ANIME-MIND

A local, emotion-first anime production engine documented in full. Nothing here is a web demo or a prompt wrapper: it is a specification for building a **2.5D layered animation pipeline** that runs on a 6 GB laptop GPU and treats performance, restraint and direction as the actual product.

**The whole design lives in [`project/`](project/README.md).**

---

## Start here

| If you want to… | Read |
|---|---|
| Understand the idea in 10 minutes | [`project/README.md`](project/README.md) |
| Know whether it is possible on this hardware | [`project/02_FEASIBILITY.md`](project/02_FEASIBILITY.md) |
| See every hard problem, ranked | [`project/03_PROBLEMS.md`](project/03_PROBLEMS.md) |
| See what the first output will look like | [`project/18_FIRST_OUTPUT.md`](project/18_FIRST_OUTPUT.md) |
| Run the thing that already works | [`engine/README.md`](engine/README.md) + [`project/25_BUILD_LOG.md`](project/25_BUILD_LOG.md) |
| Run the complete project with one command | `E:\am\.venv\Scripts\python.exe engine\run_all.py` (see below) |
| Inspect every model, key, prompt, seed, hash and measurement | [`DATA.md`](DATA.md) |
| Start building next week | [`project/17_ROADMAP.md`](project/17_ROADMAP.md) + [`project/21_TOOLING.md`](project/21_TOOLING.md) |

## Run the complete project

One command runs the whole working pipeline end to end — keyframes (skipped
when the four keys already exist), per-shot build (upscale → depth → ISNet
matte → SegFormer semantic plates → parallax → atmosphere), the QC gate
(identity, flicker, exposed fill) and the FFmpeg encode:

```bat
E:\am\.venv\Scripts\python.exe engine\run_all.py
```

### Running from PowerShell

Start in the repository root. Set `$python` to the interpreter in your configured
environment. PowerShell needs the call operator (`&`) to run an executable
whose path is quoted or stored in a variable.

```powershell
$python = 'E:\am\.venv\Scripts\python.exe'
& $python .\engine\run_all.py
```

Pass each option separately. These examples are independent, so choose the one
you need. The full pipeline and real tests require the configured model files.

```powershell
# List cases or run just one synthetic group
& $python .\engine\tools\testcases.py --list
& $python .\engine\tools\testcases.py --group image_ops --verbose

# Include real cases and save a report in a folder with spaces
& $python .\engine\tools\testcases.py --real --json '.\test reports\report.json'

# Run the gates before rendering, or skip the final encode
& $python .\engine\run_all.py --tests
& $python .\engine\run_all.py --no-encode

# Run one bench round
& $python .\bench\run_round.py --rounds 1
```

In cmd.exe, quote paths containing spaces with double quotes and omit `&`.
For example, `"C:\My Tools\venv\Scripts\python.exe" engine\tools\testcases.py --list`.
PowerShell uses `#` for comments. Leave the trailing `::` notes out when
copying the cmd.exe examples below.

Useful variants:

```bat
E:\am\.venv\Scripts\python.exe engine\run_all.py --tests        :: selftest 60 checks + 176 cases --real, then render
E:\am\.venv\Scripts\python.exe engine\run_all.py --force-keys   :: regenerate the 4 keys first (~4.5 min)
E:\am\.venv\Scripts\python.exe engine\run_all.py --no-encode    :: build shots + QC only
E:\am\.venv\Scripts\python.exe engine\run_all.py --no-upscale --no-matte
```

Default output: `E:\am\work\scene\scene.mp4` (19.5 s, 1280×720, 24 fps,
468 unique frames, 4 shots) with `scene_metrics.json` beside it. The first
render measured **84.8 s = 0.181 s/frame** on an idle machine; expect
0.18–0.27 s/frame depending on load (~2–3 min). The script exits non-zero if
the QC gate fails. `DATA.md` lists every input (models, prompts, seeds,
hashes) and every measured value (plates, nearness, QC metrics, render
timings).

## The 25-document set

```
project/
├── README.md              index, thesis, ten rules, measured machine
├── 01_VISION.md           scope: emotional drama only; success ladder
├── 02_FEASIBILITY.md      6 GB VRAM budget, throughput, storage, verdicts
├── 03_PROBLEMS.md         24 problems (P1–P24) with severity and mitigations
├── 04_ARCHITECTURE.md     9 modules, data contracts, inverse-rendering loop
├── 05_DATA_STRATEGY.md    provenance tiers A/B/C, pilot corpus, synthetic data
├── 06_INGEST_PIPELINE.md  ffmpeg, shot detection, keys, demucs, whisper, QC
├── 07_ANNOTATION_SCHEMA.md  JSON for shots, layers, emotion events, curves
├── 08_EMOTION_MODEL.md    intensity/suppression/leakage, cue vocabulary, critic
├── 09_DEPTH_MODEL.md      TOON-DEPTH: synthetic GT, DINOv2+DPT, ordinal loss
├── 10_WORLD_3D.md         2.5D layers, parallax camera, fog/dust/light maths
├── 11_CHARACTER_SYSTEM.md identity gate, expression bank, LoRA, 3D proxy
├── 12_GENERATION.md       model ladder and settings that fit in 6 GB
├── 13_DIRECTOR.md         beats → shot grammar → critique → diagnosed retake
├── 14_AUDIO.md            TTS, prosody, lip shapes, music dropout, mix
├── 15_TRAINING.md         what we train vs borrow; configs and wall-clock
├── 16_EVALUATION.md       E1–E18 metrics, boil test, restraint test, rubric
├── 17_ROADMAP.md          P0–P8 phases with gates and kill branches
├── 18_FIRST_OUTPUT.md     the 28-second v0.1 and its expected flaws
├── 19_RISKS.md            R1–R28 register, kill criteria, review cadence
├── 20_LEGAL_ETHICS.md     licences, likeness, disclosure, industry impact
├── 21_TOOLING.md          Windows setup, downloads, disk budget, smoke tests
├── 22_BUDGET.md           money, GPU-hours, human hours per finished minute
├── 23_GLOSSARY.md         genga, sakuga, ma, on twos, 2.5D, leakage
└── 24_BIBLIOGRAPHY.md     papers, datasets, tools — and where they fail
    (25_BUILD_LOG.md sits alongside: what was really built and measured)
```

## The bet, in one line

Anime is layered, deliberately under-animated and carried by timing. So: reconstruct shots as **layers + depth + camera + emotion curves**, generate 8–12 key drawings, warp them in 2.5D, deliver 24 unique frames from a procedural camera, and compute fog and light analytically — instead of diffusing every frame on a card that cannot afford it.

## Status

| Item | State |
|---|---|
| Documentation | complete (25 docs) |
| Code | **working** in [`engine/`](engine/README.md) — keyframe → upscale → depth → matte → semantic plates → parallax → edited scene → MP4 |
| Data | 4 generated keys reproduced deterministically via `engine/tools/keys.py` (see build log §12–15); 2 reference stills |
| Models | 6 pre-trained ONNX models on disk (5 in the active pipeline, RIFE unused); none trained |
| Tests | **176 named cases, all passing** — `engine/tools/testcases.py` (149 synthetic in ~6 s, 27 real-model in ~62 s with `--real`) plus the 60-check `engine/tools/selftest.py` gate; repeated full rounds via `bench/run_round.py` (11 complete rounds stored, 176/176 each) |
| Target hardware | RTX 3050 Laptop 6 GB, 20 threads, 316 GB free on E: |

The docs are the plan. `engine/` is the part that runs. `project/25_BUILD_LOG.md` records what it actually does: four generated anime keys, upscaled to 1280×720, split into semantic plates (character as one matte-defined plate over a row-filled backplate), measured by the `--qc` shot gate, cut into a 19.5-second scene with dips, at $0, with no PyTorch and no cloud. Build is 2.3–3.0 s per shot on a fresh run (5.8–7.7 s when the machine was throttled) and compositing 0.1–0.6 s per frame depending on load. Nothing here claims a film has been made.

## Test workflow

```bat
:: fast gate: 149 synthetic cases, no model files, no GPU needed (~6 s)
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py

:: full gate: synthetic + 27 real-model integration cases on E:\am (~62 s)
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --real --json E:\am\work\tests\report.json

:: one group, or the legacy 60-check regression gate
E:\am\.venv\Scripts\python.exe engine\tools\testcases.py --group plates --verbose
E:\am\.venv\Scripts\python.exe engine\tools\selftest.py
```

Every case is named, prints its measured value, and the runner exits non-zero
on any failure; cases needing models that are not installed are reported as
`skip`, not `fail`. Groups: `image_ops` 9, `camera` 11, `parallax` 20,
`atmosphere` 20, `layers` 10, `tokenizer` 1, `ddim` 3, `semantic` 17,
`plates` 14, `identity` 5, `qc` 8, `scene` 14, `render` 10, `cli` 7,
`real-assets` 7, `real-models` 10, `real-pipeline` 10. The full matrix, the
bugs it caught and the per-document verification map are in
`engine/README.md`, `project/25_BUILD_LOG.md` §16, and the end of every
`project/` document.

### Standing test bench (`bench/`)

[`bench/`](bench/README.md) holds one standalone script per case (176 files
in `bench/scripts/`) and a round runner that executes each script in its own
process and stores the results under `bench/runs/`:

```bat
:: one full round: 149 synthetic (4 workers) then 27 real (sequential)
E:\am\.venv\Scripts\python.exe bench\run_round.py

:: several rounds, or loop until bench\STOP exists
E:\am\.venv\Scripts\python.exe bench\run_round.py --rounds 3 --interval 5
E:\am\.venv\Scripts\python.exe bench\run_round.py --rounds 0 --interval 10

:: regenerate scripts if the matrix changes
E:\am\.venv\Scripts\python.exe bench\make_scripts.py
```

Every completed round in `bench/runs/round_NNNN/` has 176 per-script JSON
results, `round.json`, `summary.json` and `round.log`; summaries also append
to `bench/history.jsonl` and the newest is copied to
`bench/latest_summary.json`. Rounds are lock-protected, scratch directories
are cleaned automatically, and a round interrupted mid-run (no `summary.json`)
is moved to `bench/runs/_incomplete/` on the next start instead of being
counted. The bench code and scripts are tracked in git; `runs/`, logs and
locks are git-ignored runtime output.
