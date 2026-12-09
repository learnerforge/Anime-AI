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
