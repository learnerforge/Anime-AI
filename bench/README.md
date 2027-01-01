# bench — standalone 176-script development test bench

`bench/` holds **176 standalone test scripts** generated from the ANIME-MIND
development matrix (`engine/tools/testcases.py`) plus a round runner that
executes each script as its own Python process and stores every result under
`bench/runs/`.

It replaces the earlier `E:\am\train-test-150` folder, which was moved into the
repository here (code, scripts and complete round results together). No
training code exists to move — training is still blocked by Smart App Control
— so this folder is the project's standing test bench.

Why 176: the matrix has 176 named cases — **149 synthetic** (no model files, no
GPU needed) and **27 real-model integration** cases (ONNX Runtime DirectML
stack in `E:\am\models` + generated keys in `E:\am\work`). One script per case,
which is above the requested 150+.

## Layout

```
bench\
├── README.md               this file
├── manifest.json           ordered list of scripts: index, file, group, name, real
├── make_scripts.py         regenerates scripts/ + manifest.json from testcases.py
├── harness.py              runs one named case in a scratch dir, prints result, writes result JSON
├── scripts\                176 standalone scripts (001_s_... synthetic, 150_r_... real)
├── run_round.py            round runner: locking, stale-round recovery, parallel synthetic, sequential real
├── runs\round_0001\        complete rounds: results\*.json (176), round.json, summary.json, round.log
├── runs\_incomplete\       quarantined partial rounds (moved here automatically, never counted)
├── history.jsonl           one summary JSON line per completed round
├── latest_summary.json     summary of the newest finished round
├── state.json              next round number
├── *_console.log           stdout of manual / scheduled rounds
├── STOP                    create this file to stop a running/scheduled loop
└── tmp\                    transient scratch dirs (auto-cleaned)
```

Tracked in git: `README.md`, `.gitignore`, `harness.py`, `make_scripts.py`,
`run_round.py`, `manifest.json`, and `scripts\*.py` (the test code).
Local runtime output (`runs\`, `tmp\`, logs, `state.json`, `history.jsonl`,
`latest_summary.json`, `round.lock`) stays on disk beside the code but is
git-ignored.

Each script in `scripts\` is an independently runnable file:

```bat
E:\am\.venv\Scripts\python.exe bench\scripts\001_s_image_ops_fit_cover_returns_exact_size.py
E:\am\.venv\Scripts\python.exe bench\scripts\172_r_real_pipeline_rooftop_shot_build_yields_five_plates_with_the_subject_nearest.py
```

(from the repo root `E:\GitHub Projects\Anime-AI`). It imports `harness.py`,
looks up exactly its one case in the engine registry, runs it with a fresh
scratch directory, prints one `ok  `/`skip`/`FAIL` line with the measured
value, and exits non-zero on failure. `CASE_RESULT_JSON=<path>` writes a JSON
result; `KEEP_SCRATCH=1` keeps the scratch artifacts.

## Running rounds

```bat
:: one full round: 149 synthetic (4 workers) then 27 real (sequential), ~3-5.5 min
E:\am\.venv\Scripts\python.exe bench\run_round.py

:: several rounds back to back
E:\am\.venv\Scripts\python.exe bench\run_round.py --rounds 3 --interval 5

:: continuous local loop until bench\STOP exists
E:\am\.venv\Scripts\python.exe bench\run_round.py --rounds 0 --interval 10

:: fast synthetic-only round (~40 s)
E:\am\.venv\Scripts\python.exe bench\run_round.py --synthetic-only

:: regenerate scripts if the test matrix changes
E:\am\.venv\Scripts\python.exe bench\make_scripts.py
```

- Synthetic scripts run through a 4-worker pool; real-model scripts run one at
  a time so DirectML never holds two model sets at once (each script loads its
  own sessions).
- `round.lock` prevents overlapping rounds (a second runner exits with code 3);
  locks older than one hour are cleared automatically.
- **Recovery (added after the round 2 / round 11 interruptions):** on startup
  the runner deletes leftover `tmp\case_*` scratch directories and moves any
  `runs\round_NNNN` folder that has no `summary.json` (a round killed by sleep,
  crash or a closed terminal) to `runs\_incomplete\round_NNNN-<stamp>`. Partial
  rounds are never counted, never overwritten, and round numbering resumes from
  the highest complete round.
- `--rounds 0` loops until the `STOP` file exists; `STOP` is checked before
  every round.
- Per round, `runs\round_NNNN\` gets `results\<script>.json` (status, detail,
  error, timing, stdout/stderr tails), `round.json` (all results), `summary.json`
  (counts by group, failures, timeouts) and `round.log` (one line per script).

## Measured results

All complete rounds are stored in `runs\` (11 rounds: 1 and 3–12). History: the
2026-12-26 schedule completed rounds 1 and 3–10 (all 176/176); round 2 was interrupted at
157/176 results and the scheduled round 11 at 160/176 when the session stopped
(both partial runs, not test failures, removed when the bench moved). On
2027-01-01, after the move into the repo, two fresh full rounds were run
(11 and 12) and all 176 scripts passed in each; the runner's recovery path was
also tested by planting a fake incomplete `round_0099` and a leftover `tmp\`
dir, confirming both are cleaned/quarantined on startup.

| Round | Scripts | Passed | Failed | Wall time |
|---|---|---|---|---|
| 0001 (manual) | 176 | 176 | 0 | 194.3 s |
| 0003 | 176 | 176 | 0 | 327.2 s |
| 0004 | 176 | 176 | 0 | 309.9 s |
| 0005 | 176 | 176 | 0 | 321.7 s |
| 0006 | 176 | 176 | 0 | 319.5 s |
| 0007 | 176 | 176 | 0 | 288.3 s |
| 0008 | 176 | 176 | 0 | 306.5 s |
| 0009 | 176 | 176 | 0 | 319.2 s |
| 0010 | 176 | 176 | 0 | 294.2 s |
| 0011 (after move) | 176 | 176 | 0 | 183.3 s |
| 0012 (after move) | 176 | 176 | 0 | 173.1 s |

Every complete round: **176 passed, 0 skipped, 0 failed**. Slowest scripts are
the real shot-build/QC cases (10–18 s each), because each script reloads its
ONNX sessions — deliberate process isolation, not the speed of the in-process
matrix (`testcases.py --real` runs the same 27 cases in ~65 s with cached
sessions).

The schedule used on 2026-12-26 (an OpenCode automation every 10 minutes,
`run_round.py --rounds 1 --jobs 4 >> automation_console.log`) expired after 24
hours / 16 runs and is finished; the round 11/12 runs on 2027-01-01 were
manual. Recreate the automation if a standing schedule is wanted again;
manual rounds work at any time with the command above.

## Add a named case

Add the function to a module already imported by
[`testcases.py`](../engine/tools/testcases.py). Use `cases_core.py` for low-level
synthetic checks, `cases_stack.py` for pipeline checks with synthetic inputs,
and `cases_real.py` for integration checks that use installed assets or models.

For example, in `cases_core.py`, which already imports NumPy and the test helpers:

```python
@case("image_ops", "fit cover preserves a square target")
def check_square_cover(d):
    from anime_mind.image_ops import fit

    source = np.zeros((24, 48, 3), dtype=np.uint8)
    result = fit(source, (16, 16), "cover")
    need(result.shape == (16, 16, 3), f"unexpected shape: {result.shape}")
    return str(result.shape)
```

The decorator registers the function at import time. Reuse the relevant group
and give the case a distinct name within it. The harness uses these names to
find the check. The runner passes a scratch directory path as `d`. Write any
temporary files there. Return a short observation for the report and use
`need` to fail the case when the result is wrong.

Keep synthetic cases deterministic and independent of model files and GPUs.
For a real case, use a group such as `real-assets` and pass `real=True` to
`@case`. Raise `Skip` with a reason if an optional input is missing. A wrong
result with available inputs should still fail.

From the repository root, list the cases, run the affected group, and regenerate
the standalone scripts and manifest:

```sh
python engine/tools/testcases.py --list
python engine/tools/testcases.py --group image_ops --verbose
python bench/make_scripts.py
```

The group filter matches substrings without regard to case. For an integration
group use `--real-only --group real-assets` on a configured machine. Review
the generated changes in `bench/scripts/` and `bench/manifest.json` before
committing. The manifest records local absolute paths.
