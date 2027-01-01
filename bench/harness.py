"""Run one named ANIME-MIND test case as a standalone script.

Each generated script under ``scripts/`` calls ``main(group, name, real)``.
The harness imports the engine test registry from the repo, finds the single
matching case, runs it in its own scratch directory (under this folder's
``tmp/``), prints one result line, and optionally writes a JSON result file
when the runner sets ``CASE_RESULT_JSON``.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ROOT)  # bench/ lives directly inside the repo
ENGINE = os.path.join(REPO, "engine")
TOOLS = os.path.join(ENGINE, "tools")
TMP = os.path.join(ROOT, "tmp")

for _p in (TOOLS, ENGINE):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _registry():
    import testcases
    import cases_core  # noqa: F401
    import cases_stack  # noqa: F401
    import cases_real  # noqa: F401
    import cases_ml  # noqa: F401
    return testcases


def main(group: str, name: str, real: bool) -> int:
    t0 = time.time()
    out = {
        "group": group, "name": name, "real": bool(real),
        "status": "fail", "detail": "", "error": "", "seconds": 0.0,
    }
    scratch = None
    try:
        tc = _registry()
        matches = [c for c in tc._ALL
                   if c.group == group and c.name == name and bool(c.real) == bool(real)]
        if len(matches) != 1:
            raise LookupError(f"expected 1 case for {group!r}/{name!r}, found {len(matches)}")
        c = matches[0]
        os.makedirs(TMP, exist_ok=True)
        scratch = tempfile.mkdtemp(prefix="case_", dir=TMP)
        r = tc.run_one(c, scratch, verbose=True)
        out.update(status=r["status"], detail=r["detail"], error=r["error"],
                   seconds=r["seconds"])
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        out["seconds"] = round(time.time() - t0, 3)
    finally:
        if scratch and os.environ.get("KEEP_SCRATCH") != "1":
            shutil.rmtree(scratch, ignore_errors=True)

    tag = {"pass": "ok  ", "skip": "skip", "fail": "FAIL"}[out["status"]]
    line = f"{tag}  {group:16} {name}"
    if out["detail"]:
        line += f"  [{out['detail']}]"
    if out["error"]:
        line += "  " + out["error"].splitlines()[0]
    print(line, flush=True)

    path = os.environ.get("CASE_RESULT_JSON")
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    return 0 if out["status"] in ("pass", "skip") else 1


if __name__ == "__main__":
    print("Use one of the scripts in scripts/ (or run_round.py).")
    raise SystemExit(2)
