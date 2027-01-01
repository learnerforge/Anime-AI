# Contributing to ANIME-MIND

Thank you for helping with the engine and its documentation. Start with a small, synthetic change
that can be checked without model downloads. Keep generated videos, model weights, private data and
credentials out of commits.

## Development setup

The working runtime targets Python 3.11 on Windows. Install the packages in
[`engine/requirements.txt`](engine/requirements.txt), make sure `ffmpeg` is on `PATH`, and run the
synthetic gate from the repository root:

```bat
python -m pip install -r engine\requirements.txt
python engine\tools\testcases.py
```

The full real-model gate needs the model store and DirectML stack described in
[`PREREQUISITES.md`](PREREQUISITES.md):

```bat
python engine\tools\testcases.py --real --json work\tests\report.json
python engine\tools\selftest.py
```

## Before opening a pull request

1. Read the relevant document in [`project/`](project/README.md) and the current implementation.
2. Add or update a named synthetic case for every behaviour change.
3. Run the synthetic gate. Run `--real` when your machine has the model files, and say when it was
   unavailable.
4. Run the legacy self-test when the CLI or render path changes.
5. Check that generated artifacts, model weights, secrets and private source media are not staged.
6. Explain any measured claim with the command or artifact that produced it.

The project uses a synthetic-before-commit rule. A real-model result is useful for release evidence,
but it does not replace the fast synthetic gate.

## Pull requests

Keep one focused change per pull request. Start the description with `Closes #123` for a complete
fix or `Refs #123` when follow-up work remains. Include the commands you ran, platform assumptions,
model availability and any skipped checks. New data or models need a public source, licence and
provenance entry.

The project is MIT-licensed. By contributing, you agree that your work can be distributed under
that licence.
