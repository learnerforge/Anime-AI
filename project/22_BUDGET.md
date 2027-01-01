# 22 — Budget and Resources

Two budgets: **money** (small) and **time** (large). Most people planning a project like this get this backwards — they worry about the GPU and underestimate the hours.

All figures are estimates for the measured target machine (RTX 3050 Laptop 6 GB, 20 threads). Currency shown in USD; convert as needed.

## 22.1 Money: what you must spend

### Tier 0 — already owned (₹0 / $0)

| Item | Status |
|---|---|
| RTX 3050 Laptop 6 GB | owned |
| 20-thread CPU | owned |
| 319 GB free on E: | owned |
| Python, FFmpeg, Git, CUDA driver | installed |
| All models in the core path | free downloads (licences vary — see `20_LEGAL_ETHICS.md`) |

**The project can start today for zero money.** That is worth stating plainly, because the biggest failure mode is waiting for hardware.

### Tier 1 — spend now (recommended, ~$70–105)

| Item | Why | Cost |
|---|---|---|
| External HDD 2 TB (USB 3) | backup of code + annotations; 319 GB will not survive the film | $50–70 |
| Laptop cooling pad | sustained renders throttle a 85 W GPU in ~20 min | $15–25 |
| 32 GB USB stick or cloud | off-site copy of manifests and scripts | $5–10 |
| **Total** | | **$70–105** |

The external drive is the only genuinely important purchase. **The annotations are irreplaceable; the footage is not.** Everything else can be regenerated.

### Tier 2 — spend when a gate passes (~$200–500)

| Item | Trigger | Cost |
|---|---|---|
| 1 TB NVMe SSD (internal or USB) | storage < 40 GB free, or dataloader is I/O bound | $60–90 |
| RAM upgrade to 32 GB | if currently 16 GB and offloading is painful | $40–90 |
| Used RTX 3060 12 GB (desktop) | only after v0.1 passes and you want 2× throughput | $180–250 |
| Cloud GPU hours (A100/4090 rental) | one hero shot or a training run that will not fit | $10–40 each |

**Rule: buy nothing at Tier 2 until a gate in `17_ROADMAP.md` passes.** Hardware purchased before proof is a way of avoiding the hard work.

### Tier 3 — do not buy (yet)

| Item | Why not |
|---|---|
| RTX 4090 / 5090 | You do not have the data or the pipeline to use it. It will sit idle while you annotate. |
| Threadripper / 128 GB RAM | Not the bottleneck. |
| Cloud subscription (RunPod monthly, etc.) | Local-first is the whole thesis. Rent by the hour if needed. |
| Paid dataset licences | Solve the licence problem with synthetic data first. |

## 22.2 Money: ongoing

| Item | Monthly | Notes |
|---|---|---|
| Electricity | $5–15 | A 85 W GPU + CPU at ~150 W for 100 h/month ≈ 15 kWh |
| Cloud GPU (optional) | $0–50 | only if you rent intentionally |
| Storage backup | $0–5 | external drive is a one-off |
| **Typical** | **$5–20/month** | |

This is a cheap project. The expensive resource is your attention.

## 22.3 Time: the real budget

### Per artefact (steady state, after the pipeline exists)

| Artefact | Machine time | Human time |
|---|---|---|
| One 10 s shot (render + retakes) | 20–40 min | 20–40 min review |
| One 40 s scene (5 shots) | 3–5 h | 3–5 h |
| One 5 min sequence (30 shots) | 1–2 days | 2–3 days |
| One 30 min film (200 shots) | 3–5 weeks machine | 4–8 weeks human |

The machine and human times overlap only if you are organised; in practice, **human time is the ceiling**.

### Per phase (from `17_ROADMAP.md`)

| Phase | Calendar weeks (3–5 h/day) | Human hours |
|---|---|---|
| P0 Environment | 1 | 10–15 |
| P1 Data engine | 2–4 | 50–80 |
| P2 Corpus + emotion validation | 4–7 | 60–100 (mostly annotation) |
| P3 Synthetic renderer + depth | 6–10 | 60–100 |
| P4 Character system | 8–11 | 40–60 |
| P5 First shot | 10–13 | 30–50 |
| P6 Scene | 13–20 | 40–70 |
| P7 Sequence | 20–32 | 80–120 |
| P8 Film | 32–80 | 300–500 |
| **Total to a 30-min film** | **~18 months** | **~700–1100 h** |

At 4 h/day, 5 days/week, that is **35–55 weeks of focused work**. Anyone quoting "a month" is quoting a demo, not a film.

### The honest split

| Activity | Share of time |
|---|---|
| Annotation and human review | **40–50%** |
| Building/debugging pipeline | 25–30% |
| Training and waiting | 10–15% |
| Writing, direction, design | 10–15% |

**More than half the project is not AI work.** That is the number that surprises people, and it is also why the plan front-loads annotation validation (P2) — if the labels are wrong, every later hour is wasted.

## 22.4 GPU-hours

| Work | Hours |
|---|---|
| Depth model (2 attempts + ablations) | 25 |
| Emotion critic (2 attempts) | 12 |
| Identity embedder (optional) | 6 |
| Preference head | 8 |
| 4 character LoRAs × 2 iterations | 12 |
| Style LoRA | 3 |
| Inference: 200-shot film | 60–120 |
| Iteration/retakes (≈2× final) | 120–240 |
| **Total** | **~250–425 h** |

At ~14 usable overnight hours/night (thermal-limited), that is **~20–30 nights of GPU work** across 18 months. The GPU is not the constraint; your calendar is.

## 22.5 Value of the alternative

| Route | Cost | What you get |
|---|---|---|
| Rent an A100 for the film's inference | ~$200–600 | Faster renders, no hardware |
| Commission a 30 s animated short | $2,000–20,000 | Better quality, no pipeline, no learning |
| Existing AI video tool subscription | $20–100/month | 5 s clips with identity drift; no direction |
| **This project** | ~$100 + 700–1100 h | A pipeline, a corpus, a model, and a film |

The project only makes sense if **you want the pipeline and the learning**, not just the film. If you only want the film, commission or rent.

## 22.6 Cost per finished minute (the number to watch)

```
total_cost / finished_minutes
```

| Stage | Cost/min (money) | Human hours/min |
|---|---|---|
| v0.1 (28 s) | ~$0 marginal | 20–40 h/min |
| v0.3 (3 min) | ~$0 marginal | 10–20 h/min |
| v1.0 (30 min) | ~$3–10/min (hardware amortised) | 20–35 h/min |

Human hours per minute **do not fall much** with scale, because review and direction stay manual. Only machine time falls. That is the fundamental economics of this kind of production, and planning against it is the difference between a finished film and an abandoned one.

## 22.7 Summary

- **Money:** $70–105 to start properly; $200–500 when gates pass. Ongoing <$20/month.
- **Time:** ~700–1100 human hours to a 30-minute film; 40–50% of it annotation and review.
- **GPU:** ~250–425 hours, spread over 20–30 nights.
- **The scarce resources:** your attention, and the quality of 500 annotated clips.

The budget is not the reason this project might fail. The time is.

---

## Development test workflow — state at 2026-12-26

**Working state.** Actual cash spend on the working system: **$0**. All
software is free and local (Python, NumPy, OpenCV, ONNX Runtime DirectML,
FFmpeg); models are free downloads; no subscription, cloud GPU or API is
used. Disk: six ONNX model families ~1.60 GB under `E:\am\models` (the 8 required
ONNX graphs are 475.1 MB; the rest is the unused VAE encoder and model extras),
plus `E:\am\.venv` and the generated work products under `E:\am\work`.
Measured machine time: 43–62 s per 768×448 key, 2.3–3.0 s per fresh shot
build, 84.8 s to render the 19.5 s / 468-frame 720p scene (0.181 s/frame),
176-case test matrix in ~62 s (149 synthetic in ~6 s). None of the Tier 1–3
upgrades are required for anything that currently runs; they remain
recommendations tied to future gates. System RAM is still unmeasured, so the
"upgrade RAM first" advice cannot be costed yet.

**What verifies this document.**

- `real-assets`: the required model files total 475.1 MB and are all present
  on E:; runtime providers confirm no cloud path.
- `real-models`: 1-step SD sampling times and 64→256 upscaling run locally on
  DirectML.
- `render`/`cli`: encoding and the synthetic suite run locally in seconds
  (small synthetic frames, so absolute cost is not the production figure).
- Production timings (key 49–72 s, scene 84.8 s) are recorded in
  `25_BUILD_LOG.md` §15–16 from actual runs.
- Not covered: RAM size, training cost, human hours per finished minute —
  unchanged estimates.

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
