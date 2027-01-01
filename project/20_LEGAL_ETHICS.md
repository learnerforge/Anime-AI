# 20 — Legal and Ethics

Not legal advice. A practical framework so the project can be published, shown and (if desired) sold without a discovery process later.

## 20.1 The three questions that decide everything

1. **What was the model trained on?** (data provenance)
2. **What licence governs the model weights we use?** (model licence)
3. **What does the output contain?** (similarity to protected characters, real people, voices)

Every release must be able to answer all three in writing.

## 20.2 Training data: the legal landscape in brief

| Jurisdiction | Position relevant here |
|---|---|
| **US** | Fair use is a four-factor test; transformative use has been favoured in some recent cases, but the outcome for style-training on copyrighted animation is unsettled. Commercial use weighs against. |
| **EU** | DSM Directive Art. 4 permits text and data mining for commercial purposes **unless the rights-holder has opted out** (machine-readable reservation of rights). Opt-outs are common on artist platforms. |
| **UK** | Narrow TDM exception for non-commercial research; commercial mining generally needs a licence. |
| **Japan** | Art. 30-4 permits analysis-type use broadly, but not use that substitutes for the original or unreasonably prejudices the rights-holder; commercial exploitation of style is contested. |
| **India** | Fair dealing for research/private study/criticism; commercial training is not clearly covered. |

**Conclusion:** there is no jurisdiction where "I downloaded anime and trained a commercial model" is safely settled. Treat it as high-risk and avoid it for anything shipped.

## 20.3 The policy this project adopts

Stricter than the law requires, because being defensible is worth more than being maximal.

### Tier A — clean path (may be shipped)

- Your own synthetic renders.
- Commissioned art with a written assignment of rights.
- CC0 / public domain material.
- Outputs of models whose licences permit commercial use of outputs (SDXL/OpenRAIL, Wan Apache-2.0, See-through Apache-2.0, ACE-Step MIT) — subject to their use restrictions.
- Licensed stock and music with a receipt.

### Tier B — research path (never shipped in weights)

- CC-BY-NC datasets (Sakuga-42M), academic corpora, scraped broadcast footage.
- Used for: analysis, benchmarking, evaluation, internal studies, and training **research models that are never released and never used for released output**.
- If a Tier B model is used to produce an image that appears in a public release, that is a violation of this policy. Enforce it technically: the render manifest records which models touched the shot.

### Tier C — reference only

- Real anime used as human visual reference, mood boards, or comparison in a paper.
- Never enters a model, never enters a shipped render.

### The clean-room rule

> If a shot is intended for release, every model in its render chain must be Tier A.

This is checkable: the render manifest lists models; the release script refuses to export a shot whose chain contains a Tier B model. Automate the rule; do not rely on memory.

## 20.4 Model licence register

Keep `LICENSES.md` in the repo. One row per checkpoint, not per model family.

| Model | Licence | Commercial output | Training derivatives | Notes |
|---|---|---|---|---|
| SDXL base | CreativeML OpenRAIL-M | yes, with use restrictions | yes | restrictions include no illegal/harmful use |
| Illustrious XL v2 | OpenRAIL-M (per model card) | yes | yes | verify the specific checkpoint card |
| WAI-Illustrious | see card | usually yes | usually yes | "sell images, not the model" |
| NoobAI-XL | Fair AI Public License | **no** | restricted | do not ship |
| SD1.5 anime merges | OpenRAIL-M | yes | yes | check the merge's card |
| Wan2.1 / 2.2 | Apache-2.0 | yes | yes | |
| AniSora V3 | Apache-2.0 | yes | check weights' provenance | |
| LTX-2 | LTX-2 Community Licence | check terms | check terms | read before shipping |
| See-through | Apache-2.0 | yes | yes | |
| Depth Anything V2 | Apache-2.0 (small) / check larger | yes | yes | |
| Video Depth Anything | Apache-2.0 | yes | yes | |
| SAM 2 | Apache-2.0 (code) / check weights | yes | yes | |
| Hunyuan3D 2.5 | Tencent Hunyuan licence | check | check | not fully open |
| IndexTTS-2 | check repo | check | check | |
| Chatterbox | MIT | yes | yes | pinned version; upstream retired |
| Kokoro | Apache-2.0 | yes | yes | |
| XTTS v2 | CPML (non-commercial) | **no** | no | do not ship |
| ACE-Step 1.5 | MIT | yes | yes | |
| MusicGen weights | CC-BY-NC | **no** | no | research only |
| Stable Audio Open | Stability community licence | check | check | |

**Rule:** a model without a verified licence row cannot enter the render chain.

## 20.5 Output: copyright and ownership

- In most jurisdictions, copyright requires human authorship. Fully machine-generated output may have **no** copyright protection — meaning you cannot stop others from using it, and you may not be able to license it exclusively.
- Human contributions (script, character design, editing, direction) can be protected; the rendered pixels alone may not be.
- Practical consequence: **the value is in the characters, the story and the pipeline**, not in the frames. Protect those (contracts, trademarks where appropriate, documented authorship).

## 20.6 Likeness, voice, and real people

Hard rules:

1. **No voice cloning of real people** — actors, singers, streamers, anyone — without a written, specific, revocable consent.
2. **No likeness of real people** in characters, even "inspired by".
3. **No training on a real person's footage** to reproduce them.
4. Synthetic voices only, or voices recorded by you/consenting collaborators.

Anime fandom has a long history of unauthorised derivative work. That tolerance does not transfer to a product, and it certainly does not transfer to a synthetic replica of a working actor's voice.

## 20.7 Style, artists, and the uncomfortable question

The project learns "anime style" at a genre level. It must not learn "the style of [living artist]".

- Do not name living artists in prompts or triggers.
- Do not train a LoRA on a single living artist's work.
- Do not market output as "in the style of X".
- If a style is specific enough that a professional could identify the artist, it is too specific.

This is both an ethical position and a practical one: an identifiable imitation invites the exact dispute the project cannot afford.

## 20.8 Characters

- Do not generate existing copyrighted characters, even "for a test", in anything you publish.
- Run a similarity check against a reference library of known characters before release (`03_PROBLEMS.md` P16). A CLIP/DINOv2 embedding + human review on the top matches is enough.
- Keep characters original by construction: commissioned designs, documented, with dated files.

## 20.9 Disclosure

Every public release carries:

```
Characters and animation generated with ANIME-MIND, a local AI production
pipeline. Story, character design and direction by <name>. Models used:
<list>. No copyrighted footage was used in the released model.
```

Disclosure is not an apology. It is the difference between a project people trust and one they suspect.

## 20.10 The industry question

Be honest about it:

- This does not replace animators. It replaces *previz, animatics, and iteration*, which is where most of the wasted labour is.
- The realistic near-term use is a solo creator or a small studio making a short they could not otherwise afford.
- The realistic harm is downward pressure on entry-level in-betweening work. Acknowledge it; do not pretend the technology is neutral.
- If the project ever generates revenue, a stated policy of commissioning human work for character design and key art is both ethical and improves quality.

## 20.11 Takedown and correction process

Have one before you need it:

1. A contact address for rights-holder requests.
2. A 72-hour response commitment.
3. Ability to identify which source produced which frame (this is why provenance exists).
4. Ability to remove a source and re-render affected shots.
5. A public changelog of removals.

The provenance schema in `05_DATA_STRATEGY.md` is what makes this possible in hours instead of weeks.

## 20.12 Release checklist

- [ ] Every model in the render chain has a verified licence row
- [ ] No Tier B model touched a released shot (verified by manifest)
- [ ] No real-person voice, face, or likeness
- [ ] No existing copyrighted character (similarity check + human review)
- [ ] No living artist named in prompts, tags, or marketing
- [ ] Script, character designs and direction documented with dates and authorship
- [ ] Disclosure line present
- [ ] Music and SFX licensed or generated by a Tier A model
- [ ] Takedown contact published
- [ ] A copy of the manifests archived

## 20.13 The ethical core

The project's own thesis is that emotion, restraint and direction are what make anime worth watching. The ethical stance follows from it: **use the machine to make something that could not otherwise exist, not to imitate something that already does.** That single principle resolves most of the cases in this document without needing a lawyer.

---

## Development test workflow — state at 2026-12-26

**Working state.** The working system installs six pre-trained ONNX model families in
`E:\am\models` and generates keyframes with Anything V5. No anime footage has
been ingested, no training corpus exists, no voice cloning or likeness model
runs, and no cloud service or third-party API is called. The keys manifest
(`keys.json`) records prompt, negative, steps, cfg, size, seed, timings,
provider and file — provenance for what was generated, but **not** a licence
field. The rendered MP4s in `E:\am\work` are test artifacts, not a released
film; the policy in §20.3 (Tier A clean path, disclosure, no non-commercial
checkpoint in a shipped release) still has to be applied before anything is
published.

Licence notes for the installed stack: Anything V5 — CreativeML OpenRAIL-M
(use restrictions apply); Real-ESRGAN anime weights — BSD-3-Clause; RIFE — MIT;
Depth Anything V2 Small — Apache-2.0; ISNet-anime (`skytnt/anime-seg`) —
Apache-2.0; SegFormer-B0 ADE20K (`Xenova/segformer-b0-finetuned-ade-512-512`,
weights from `nvidia/segformer-b0-finetuned-ade-512-512`) — HF licence field is
empty, **confirm before shipping**.

**What verifies this document.**

- `real-assets`: the 8 required ONNX graphs exist and are sized (475.1 MB
  required; ~1.6 GB on disk with the extra VAE encoder), DirectML is the
  runtime, the four keys and manifest match the sheet, the tokenizer files
  come from the Anything V5 export, and the random case is recorded.
- `real-models` / `real-pipeline`: the installed models actually run on this
  machine (so the licence list describes what is really in use, not a wish
  list).
- Not covered: licence compliance itself — no test reads licence files or
  audits output against OpenRAIL-M use restrictions. That remains a human
  review step.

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
