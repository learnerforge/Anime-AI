"""Run rounds of the 176 standalone scripts and store everything under runs/.

One round = every script in scripts/ executed as its own Python process.
Synthetic scripts run with a small worker pool; real-model scripts run one at
a time so DirectML never holds two model sets at once. Results are written to
runs/round_NNNN/ (per-script JSON + combined round JSON + round log) and
appended to history.jsonl. A lock file prevents two rounds overlapping.

Examples:
    python run_round.py                       # one full round
    python run_round.py --rounds 3            # three back-to-back rounds
    python run_round.py --rounds 0            # loop until STOP file appears
    python run_round.py --synthetic-only      # fast synthetic round
    python run_round.py --jobs 4 --interval 5
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ROOT)  # bench/ lives directly inside the repo
PY = sys.executable
RUNS = os.path.join(ROOT, "runs")
TMP = os.path.join(ROOT, "tmp")
LOCK = os.path.join(ROOT, "round.lock")
STATE = os.path.join(ROOT, "state.json")


def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def acquire_lock():
    if os.path.exists(LOCK):
        age = time.time() - os.path.getmtime(LOCK)
        if age < 3600:
            return False
        os.remove(LOCK)  # stale lock from a killed run
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps({"pid": os.getpid(), "started": now()}))
    return True


def release_lock():
    try:
        os.remove(LOCK)
    except OSError:
        pass


def cleanup_scratch():
    """Remove leftover per-case scratch directories under tmp/."""
    if not os.path.isdir(TMP):
        return 0
    removed = 0
    for name in os.listdir(TMP):
        p = os.path.join(TMP, name)
        try:
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
            removed += 1
        except OSError:
            pass
    return removed


def quarantine_incomplete():
    """Move round dirs without summary.json to runs/_incomplete/.

    A round directory can be left behind without summary.json only when the
    process was killed mid-round (sleep, crash, closed terminal). Those partial
    rounds are not real round results and must never be counted as rounds.
    """
    moved = []
    if not os.path.isdir(RUNS):
        return moved
    for d in sorted(glob.glob(os.path.join(RUNS, "round_*"))):
        if not os.path.isdir(d) or os.path.exists(os.path.join(d, "summary.json")):
            continue
        dest_root = os.path.join(RUNS, "_incomplete")
        os.makedirs(dest_root, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(os.path.getmtime(d)))
        dest = os.path.join(dest_root, os.path.basename(d) + "-" + stamp)
        if os.path.exists(dest):
            shutil.rmtree(dest)
        shutil.move(d, dest)
        moved.append((os.path.basename(d), dest))
    return moved


def run_script(entry, round_dir, timeout):
    script = os.path.join(ROOT, entry["file"].replace("/", os.sep))
    slug = os.path.splitext(os.path.basename(script))[0]
    res_path = os.path.join(round_dir, "results", slug + ".json")
    env = dict(os.environ)
    env["CASE_RESULT_JSON"] = res_path
    env.setdefault("PYTHONIOENCODING", "utf-8")
    t0 = time.time()
    timed_out = False
    try:
        p = subprocess.run([PY, script], cwd=REPO, env=env, capture_output=True,
                           text=True, errors="replace", timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -9
        out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = f"timeout after {timeout}s"
    wall = round(time.time() - t0, 3)
    res = read_json(res_path, None)
    if res is None:
        res = {
            "group": entry["group"], "name": entry["name"], "real": entry["real"],
            "status": "fail", "detail": "",
            "error": err.strip()[-2000:] or f"exit {rc} without result JSON",
            "seconds": wall,
        }
    res.update({
        "index": entry["index"], "file": entry["file"], "returncode": rc,
        "wall_seconds": wall, "timed_out": timed_out, "at": now(),
        "stdout": out.strip()[-4000:], "stderr": err.strip()[-4000:],
    })
    write_json(res_path, res)
    return res


def run_round(manifest, num, args):
    t0 = time.time()
    round_dir = os.path.join(RUNS, f"round_{num:04d}")
    os.makedirs(os.path.join(round_dir, "results"), exist_ok=True)
    entries = manifest["scripts"]
    if args.synthetic_only:
        entries = [e for e in entries if not e["real"]]
    synth = [e for e in entries if not e["real"]]
    real = [e for e in entries if e["real"]]

    results = []
    print(f"[{now()}] round {num:04d}: {len(entries)} scripts "
          f"({len(synth)} synthetic, {len(real)} real)", flush=True)

    if synth:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            futs = [ex.submit(run_script, e, round_dir, args.timeout) for e in synth]
            for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                if args.verbose or r["status"] != "pass":
                    tag = {"pass": "ok  ", "skip": "skip", "fail": "FAIL"}[r["status"]]
                    print(f"  s {tag} {r['group']:16} {r['name']}", flush=True)

    for k, e in enumerate(real, 1):
        r = run_script(e, round_dir, args.real_timeout)
        results.append(r)
        tag = {"pass": "ok  ", "skip": "skip", "fail": "FAIL"}[r["status"]]
        print(f"  r [{k:02d}/{len(real)}] {tag} {r['group']:16} {r['name']}"
              f"  ({r['wall_seconds']:.1f}s)", flush=True)
        if r["status"] == "fail":
            print("      " + (r["error"].splitlines()[0] if r["error"] else ""), flush=True)

    results.sort(key=lambda r: r["index"])
    elapsed = round(time.time() - t0, 2)
    passed = sum(r["status"] == "pass" for r in results)
    skipped = sum(r["status"] == "skip" for r in results)
    failed = sum(r["status"] == "fail" for r in results)
    by_group = {}
    for r in results:
        g = by_group.setdefault(r["group"], {"pass": 0, "skip": 0, "fail": 0})
        g[r["status"]] += 1
    summary = {
        "round": num, "started": now(), "finished": now(),
        "scripts": len(results), "passed": passed, "skipped": skipped,
        "failed": failed, "seconds": elapsed, "jobs": args.jobs,
        "synthetic_only": bool(args.synthetic_only), "groups": by_group,
        "failures": [{"group": r["group"], "name": r["name"],
                      "error": r["error"][:500]} for r in results if r["status"] == "fail"],
        "timed_out": [r["name"] for r in results if r["timed_out"]],
        "dir": round_dir,
    }
    write_json(os.path.join(round_dir, "summary.json"), summary)
    write_json(os.path.join(round_dir, "round.json"), {"summary": summary, "results": results})
    with open(os.path.join(round_dir, "round.log"), "w", encoding="utf-8") as f:
        for r in results:
            tag = {"pass": "ok  ", "skip": "skip", "fail": "FAIL"}[r["status"]]
            line = f"{tag}  {r['group']:16} {r['name']}"
            if r.get("detail"):
                line += f"  [{r['detail']}]"
            if r["status"] == "fail":
                line += "  " + (r["error"].splitlines()[0] if r["error"] else "")
            f.write(line + "\n")
        f.write(f"\n{len(results)} scripts: {passed} passed, {skipped} skipped, "
                f"{failed} failed in {elapsed:.1f}s\n")
    with open(os.path.join(ROOT, "history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    write_json(os.path.join(ROOT, "latest_summary.json"), summary)
    cleanup_scratch()
    print(f"[{now()}] round {num:04d} done: {passed} passed, {skipped} skipped, "
          f"{failed} failed in {elapsed:.1f}s -> {round_dir}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=1,
                    help="number of rounds (0 = loop until STOP file)")
    ap.add_argument("--interval", type=float, default=0.0,
                    help="seconds to sleep between rounds")
    ap.add_argument("--jobs", type=int, default=4,
                    help="parallel workers for synthetic scripts")
    ap.add_argument("--timeout", type=float, default=180.0, help="synthetic script timeout (s)")
    ap.add_argument("--real-timeout", type=float, default=420.0, help="real script timeout (s)")
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--stop-file", default=os.path.join(ROOT, "STOP"))
    a = ap.parse_args()

    if not acquire_lock():
        print("another round is already running (round.lock); exiting", flush=True)
        return 3
    try:
        manifest = read_json(os.path.join(ROOT, "manifest.json"), None)
        if not manifest or not manifest.get("scripts"):
            print("manifest.json missing; run make_scripts.py first", flush=True)
            return 2
        stale_tmp = cleanup_scratch()
        if stale_tmp:
            print(f"cleaned {stale_tmp} leftover scratch dir(s) from tmp/", flush=True)
        for name, dest in quarantine_incomplete():
            print(f"moved incomplete round {name} -> {dest}", flush=True)
        state = read_json(STATE, {"next_round": 1})
        if not isinstance(state.get("next_round"), int):
            state = {"next_round": 1}
        # Never overwrite an existing complete round directory.
        existing = [int(m.group(1)) for p in glob.glob(os.path.join(RUNS, "round_*"))
                    for m in [re.search(r"round_(\d+)$", p)] if m]
        state["next_round"] = max(state["next_round"], (max(existing) + 1) if existing else 1)

        done = 0
        failures = 0
        while True:
            if os.path.exists(a.stop_file):
                print(f"stop file present ({a.stop_file}); stopping", flush=True)
                break
            num = state["next_round"]
            summary = run_round(manifest, num, a)
            state["next_round"] = num + 1
            state["last_round"] = num
            state["last_finished"] = now()
            write_json(STATE, state)
            done += 1
            if summary["failed"]:
                failures += summary["failed"]
            if a.rounds and done >= a.rounds:
                break
            # Sleep in small slices so a STOP file is noticed quickly.
            end = time.time() + max(0.0, a.interval)
            while time.time() < end:
                if os.path.exists(a.stop_file):
                    break
                time.sleep(min(1.0, max(0.05, end - time.time())))
        return 1 if failures else 0
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
