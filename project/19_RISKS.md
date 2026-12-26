# 19 — Risk Register

Formal register. Each risk has an early-warning signal so it is caught while it is still cheap.

Likelihood/impact: L/M/H. **Owner: you** for all of them, which is itself the largest risk.

## 19.1 Technical

| ID | Risk | L | I | Early warning | Mitigation | Contingency |
|---|---|---|---|---|---|---|
| R1 | Pipeline never reaches one usable shot | M | H | week 10, no shot passes boil | gates at 0.1a–0.1d | ship the analysis tool instead |
| R2 | Depth model underperforms teacher | M | M | ordinal acc < 0.75 after 40k steps | layer masks as input; finetune on real | use teacher + ordinal head |
| R3 | Identity drift at angles | H | H | grid test < 15/20 | proxy conditioning, restrict angles | rewrite shots to front/3-4 only |
| R4 | Temporal boil | M | H | warp err > 0.03 | keys-only, composite, reject | lower motion, longer holds |
| R5 | 6 GB OOM on a critical model | H | M | repeated OOM at batch 1 | quantise, offload, tile | drop the feature |
| R6 | Thermal throttling kills jobs | H | L | throughput drops 30% after 20 min | markers, checkpoints, cooling | schedule overnight only |
| R7 | Windows toolchain breakage | H | M | mmcv/flash-attn build fails | avoid source builds, ONNX/GGUF | WSL2 or a Linux box |
| R8 | Data loss (disk/corruption) | L | H | — | manifests in git, checksums, external backup of code + annotations | re-ingest from sources |
| R9 | LLM planner produces invalid JSON | M | L | validator failures > 10% | schema + 3 repairs + fallback list | hand-authored shot lists |
| R10 | LoRA overfits artefacts | M | M | faces inherit a stray line | clean sheets, small rank, early stop | re-clean and retrain |

## 19.2 Data

| ID | Risk | L | I | Early warning | Mitigation | Contingency |
|---|---|---|---|---|---|---|
| R11 | Legal challenge to training data | M | H | a rights-holder notice | Tier A only for shipped models; Tier B research-only | retrain on synthetic + commissioned |
| R12 | Dataset too small / too narrow | H | M | model generalises poorly | 8–12 shows, 30–50 identities | synthetic expansion |
| R13 | Annotation too slow or inconsistent | M | H | < 20 clips/week; κ < 0.4 | cue-first protocol, 25-clip blocks | reduce to 150 clips and 6 emotions |
| R14 | Split leakage inflates metrics | H | H | suspiciously high val accuracy | split by show, automated check | re-split and re-evaluate |
| R15 | Storage exhaustion | M | M | < 40 GB free | delete sources after extraction, JPEG q2 | buy a 1 TB drive (₹6–10k) |
| R16 | Source footage disappears (takedown) | M | M | 404s on re-check | store hashes + keyframes, not necessarily video | replace the source |

## 19.3 Product / creative

| ID | Risk | L | I | Early warning | Mitigation | Contingency |
|---|---|---|---|---|---|---|
| R17 | Technically fine, emotionally dead | H | H | rubric "feeling" ≤ 2 while craft ≥ 4 | restraint test, silence test, holds | rewrite with a human writer |
| R18 | Everything looks the same | M | M | all shots share a palette/lighting | per-scene look cards, varied lenses | regrade per scene |
| R19 | Scope creep (fights, crowds, 3D) | H | H | new ideas each week | this document, gates | say no in writing |
| R20 | Demo-versus-film gap (03 P20) | H | M | outsiders assume it is nearly done | publish the checklist | reset expectations early |
| R21 | Solo burnout / bus factor | M | H | missed weeks, no commits | milestones that demo alone, `DECISIONS.md` | pause cleanly at a gate |

## 19.4 Legal / ethical

| ID | Risk | L | I | Early warning | Mitigation | Contingency |
|---|---|---|---|---|---|---|
| R22 | Model licence violation (e.g. NC checkpoint) | M | H | a NoobAI-derived file in the shipped path | licence register per model | re-render the shot with a clean model |
| R23 | Output resembles a copyrighted character | M | H | similarity check flags it | similarity check + synthetic training | re-design the character |
| R24 | Voice cloning of a real person | L | H | a reference clip from a film | synthetic/consented voices only | regenerate the line |
| R25 | Failure to disclose AI generation | M | M | release checklist skipped | disclosure line in credits | amend the release |

## 19.5 Financial

| ID | Risk | L | I | Early warning | Mitigation | Contingency |
|---|---|---|---|---|---|---|
| R26 | Cloud costs balloon during renders | M | M | > $50 in a week | local-first, batch overnight, spot | cap spend, reduce resolution |
| R27 | Hardware purchase before proof | M | M | "if I had a 3090…" | buy only after v0.1 passes | — |
| R28 | Opportunity cost (months for 30 s) | M | M | no artefact for 6 weeks | weekly visible artefact rule | re-scope to a short film |

## 19.6 The three risks that actually end projects

**R1 (never ships a shot)** — mitigated only by the aggressive early gates. Build the worst possible version of the full pipeline in week 6, even if every part is a fallback. A complete bad pipeline beats a perfect subsystem.

**R13 (annotation collapse)** — mitigated by starting with 40 clips, not 500. Momentum matters more than coverage at the beginning.

**R21 (burnout)** — mitigated by making every phase end in something you can show someone. A project with no visible artefact for two months is already dead; it just has not stopped moving.

## 19.7 Kill criteria

Decide now, obey later.

| Checkpoint | Kill if | Then |
|---|---|---|
| Week 6 | no end-to-end ingest + 40 labels | reduce scope to analysis/previz tool |
| Week 10 | depth ordinal < 0.75 after 2 runs | use teacher, drop "own depth model" claim |
| Week 13 | no shot passes 5/9 checks | re-scope to stills + animatic |
| Week 20 | scene rubric < 3 | rewrite with a human writer, keep the pipeline |
| Week 32 | 3 min is not watchable | short film (5 min) is the product |
| Month 6 | no external viewer completes a scene | stop production, publish the research |

These are not failure states. They are **decision points that prevent a slow, silent collapse**.

## 19.8 Review cadence

- **Weekly:** what artefact exists that did not exist last week? If none, the week failed regardless of hours spent.
- **Monthly:** re-read `03_PROBLEMS.md` and mark which problems are actually biting. Update the register.
- **Per phase:** gate review against `16_EVALUATION.md` with someone who did not build it.

## 19.9 What "managed risk" looks like

Not "no risks". It looks like: a written gate, a measured artefact, a decision log, a fallback for every critical module, and the willingness to say "this model did not work, I am using the teacher" without treating it as a personal failure.

The project is not fragile because the models are hard. It is fragile because it is one person with one GPU and a very ambitious idea. The register exists to keep that ambition honest.

---

## Development test workflow — state at 2026-12-26

**Working state.** The matrix and QC gate now turn several technical risks
from assumptions into measurements, and one was a real defect that is fixed:

| Risk area | What is measured now | Evidence |
|---|---|---|
| Tile seams / upscaler artefacts | Tiled Real-ESRGAN now copies only each tile's interior partition; tile-vs-whole mean diff 0.0035 (was 0.033), brightness shift 8.6e-05 on a synthetic key, 0.0001 on a 100×300 frame | `real-models`; fix in `25_BUILD_LOG.md` §16 |
| Subject matte leak | ISNet runs on the plain `matte_key`: rooftop coverage 24.05 % plain vs 72.78 % on the sharpened ESRGAN key (asserted regression) | `real-pipeline` |
| Rest-frame identity / clipping | Un-premultiply error ≤ 6e-8 on synthetic fringe; real rooftop identity 0.00087 mean, 0.00013 hot fraction vs gate 0.005 | `plates`, `qc`, `real-pipeline` |
| Temporal boil / flicker | Flicker mean/max along the camera path; rooftop 0.0060/0.0087 vs gates 0.010/0.020; rigid plates | `qc`, `real-pipeline` |
| Invented fill / disocclusion | `exposed_fill` 0.0048 on rooftop vs gate 0.050; only the solid matte core is row-filled | `qc`, `real-pipeline` |
| Compute ceiling | 0.181 s/frame at 1280×720 for the 19.5 s scene; 0.231 s/frame random single shot | `25_BUILD_LOG.md` §15.6–15.7 |
| Semantic ordering drift | `+N` priors, prior blending, guard ring, drop-below verified | `semantic`, `plates` |
| CLIP tokenizer replacement | Canonical ids, 77-token pad, prompt sensitivity | `real-assets` |

Risks that **no test closes**: system RAM still unmeasured; training is
blocked (Smart App Control, no admin); identity across shots relies on
prompt+seed; licences are not machine-audited (SegFormer-B0 HF licence field
empty; Anything V5 OpenRAIL-M); human time (~700–1,100 hours to a 30-minute
film) is untouched by any of this. Kill criteria in §19.7 remain unchanged;
a green matrix means the small implemented slice behaves as specified, not
that the project risks are retired.

**What verifies this document.**

- `real-pipeline` (10), `qc` (8), `plates` (14), `semantic` (17),
  `real-models` (10), `cli` (7) cover the rows above that have code.
- `selftest.py` covers the earlier defects (fog depth double-count, seam
  continuity, un-premultiply).
- Not covered: RAM, licences, training feasibility, identity quality, human
  effort.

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
