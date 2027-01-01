"""Development test matrix for ANIME-MIND: 309 named cases (276 synthetic + 33 real).

Run the fast synthetic matrix (no GPU, no model files, a few seconds):

    python engine/tools/testcases.py

Add the real-model integration cases (needs the models and keys under E:\\am):

    python engine/tools/testcases.py --real

Every case is a named check, not a loose script. The runner prints pass / skip /
fail per case with the observed value, writes a JSON report with ``--json``,
and exits non-zero if anything failed. Cases that need files which are not
installed raise ``Skip`` and are reported as ``skip`` rather than ``fail``, so
the synthetic matrix stays a pure gate.

    --list            print every case (group, name, real/synthetic) and exit
    --group TEXT      only run cases whose group contains TEXT
    --real            add the real-model integration cases
    --real-only       run only the integration cases
    --json PATH       write the full result list for the build log / CI
    --verbose         print tracebacks for failures
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
REPO = os.path.dirname(ENGINE)
sys.path.insert(0, ENGINE)
sys.path.insert(0, HERE)

# When this file is run as a script, the case modules do ``from testcases
# import case``. Point that name at this exact module so they register into
# the same lists instead of a second copy of the runner.
sys.modules.setdefault("testcases", sys.modules[__name__])

MODEL_ROOT = r"E:\am\models"
WORK_ROOT = r"E:\am\work"
GEN_DIR = os.path.join(WORK_ROOT, "gen")
RANDOM_DIR = os.path.join(WORK_ROOT, "random")


class Skip(Exception):
    """Raised when a case needs optional files that are not installed."""


@dataclass
class Case:
    group: str
    name: str
    fn: object
    real: bool = False


SYNTHETIC: list[Case] = []
REAL: list[Case] = []
_ALL: list[Case] = []


def need(cond, why: str) -> None:
    if not cond:
        raise AssertionError(why)


def case(group: str, name: str, real: bool = False):
    """Register a named test case. The function receives a scratch directory."""
    def deco(fn):
        c = Case(group, name, fn, real)
        _ALL.append(c)
        (REAL if real else SYNTHETIC).append(c)
        return fn
    return deco


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", s)[:80]


def run_one(c: Case, root: str, verbose: bool = False) -> dict:
    d = os.path.join(root, slug(c.group), slug(c.name))
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    try:
        detail = c.fn(d)
        status = "pass"
        err = ""
    except Skip as exc:
        detail = str(exc)
        status = "skip"
        err = ""
    except Exception as exc:  # noqa: BLE001 - the runner must never abort
        detail = ""
        status = "fail"
        err = f"{type(exc).__name__}: {exc}"
        if verbose:
            err += "\n" + traceback.format_exc()
    return {
        "group": c.group,
        "name": c.name,
        "kind": "real" if c.real else "synthetic",
        "status": status,
        "detail": detail or "",
        "error": err,
        "seconds": round(time.time() - t0, 3),
    }


def select(args) -> list[Case]:
    if args.real_only:
        cases = list(REAL)
    elif args.real:
        cases = list(_ALL)
    else:
        cases = list(SYNTHETIC)
    if args.group:
        g = args.group.lower()
        cases = [c for c in cases if g in c.group.lower()]
    return cases


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--real", action="store_true", help="add real-model cases")
    ap.add_argument("--real-only", action="store_true", help="only real cases")
    ap.add_argument("--group", default=None, help="substring filter on group")
    ap.add_argument("--list", action="store_true", help="list cases and exit")
    ap.add_argument("--json", default=None, help="write the JSON report here")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep scratch files")
    a = ap.parse_args()

    # Importing the case modules registers every case.
    import cases_core  # noqa: F401
    import cases_stack  # noqa: F401
    import cases_real  # noqa: F401
    import cases_ml  # noqa: F401

    if a.list:
        for c in select(a):
            print(f"{'real' if c.real else 'synth':5}  {c.group:16}  {c.name}")
        print(f"\n{len(SYNTHETIC)} synthetic, {len(REAL)} real, {len(_ALL)} total")
        return 0

    cases = select(a)
    if not cases:
        print("no cases selected")
        return 1

    root = tempfile.mkdtemp(prefix="anime_mind_cases_")
    results = []
    t0 = time.time()
    for c in cases:
        r = run_one(c, root, a.verbose)
        results.append(r)
        tag = {"pass": "ok  ", "skip": "skip", "fail": "FAIL"}[r["status"]]
        line = f"{tag}  {c.group:16} {c.name}"
        if r["detail"]:
            line += f"  [{r['detail']}]"
        if r["error"]:
            line += f"  {r['error'].splitlines()[0]}"
        print(line, flush=True)
    elapsed = time.time() - t0

    passed = sum(r["status"] == "pass" for r in results)
    skipped = sum(r["status"] == "skip" for r in results)
    failed = sum(r["status"] == "fail" for r in results)
    by_group: dict[str, dict[str, int]] = {}
    for r in results:
        g = by_group.setdefault(r["group"], {"pass": 0, "skip": 0, "fail": 0})
        g[r["status"]] += 1
    print()
    for g, n in by_group.items():
        print(f"  {g:18} {n['pass']:3} pass  {n['skip']:3} skip  {n['fail']:3} fail")
    print(f"\n{len(results)} cases: {passed} passed, {skipped} skipped, "
          f"{failed} failed in {elapsed:.1f}s")
    if failed:
        print("FAILED:")
        for r in results:
            if r["status"] == "fail":
                print(f"  {r['group']} / {r['name']}: {r['error']}")

    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)) or ".", exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({
                "cases": len(results), "passed": passed, "skipped": skipped,
                "failed": failed, "seconds": round(elapsed, 2),
                "synthetic_total": len(SYNTHETIC), "real_total": len(REAL),
                "groups": by_group, "results": results,
            }, f, indent=2)
        print(f"report -> {a.json}")

    if not a.keep:
        import shutil
        shutil.rmtree(root, ignore_errors=True)
    else:
        print(f"scratch kept -> {root}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
