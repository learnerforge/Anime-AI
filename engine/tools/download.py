"""Resumable Hugging Face downloader. No dependencies beyond the stdlib."""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request

HF = "https://huggingface.co"


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:6.1f} {unit}"
        n /= 1024
    return f"{n:6.1f} TB"


def remote_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:
        return None


def download(repo: str, filename: str, out_dir: str) -> str:
    url = f"{HF}/{repo}/resolve/main/{filename}"
    dest = os.path.join(out_dir, filename.replace("/", os.sep))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    total = remote_size(url)
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if total and have == total:
        print(f"skip  {filename} ({human(total)}) already complete")
        return dest
    if total and have > total:
        have = 0
        os.remove(dest)
    req = urllib.request.Request(url)
    if have:
        req.add_header("Range", f"bytes={have}-")
    print(f"get   {filename}  {human(have)} / {human(total or 0)}")
    start = time.time()
    last = start
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "ab") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            have += len(chunk)
            now = time.time()
            if now - last > 5:
                speed = have / max(now - start, 1e-6) / 2**20
                pct = 100.0 * have / total if total else 0
                print(f"      {human(have)} / {human(total or 0)}  {pct:5.1f}%  {speed:5.1f} MB/s", flush=True)
                last = now
    size = os.path.getsize(dest)
    if total and size != total:
        raise RuntimeError(f"incomplete {filename}: {size} != {total}")
    print(f"done  {filename}  {human(size)}")
    return dest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    for fn in a.files:
        download(a.repo, fn, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
