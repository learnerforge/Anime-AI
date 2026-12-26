"""Generate a sheet of keyframes deterministically from JSON.

    python engine/tools/keys.py --sheet engine/examples/keys_example.json ^
        --out E:/am/work/gen

The sheet records prompt, negative, seed, size, steps and cfg for every key,
so a scene can be rebuilt from scratch after the work directory is gone.
Character continuity uses the fixed-seed + `{character}` template in
`anime_mind/identity.py`. Existing files are skipped unless `--force`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anime_mind.identity import prompt_for
from anime_mind.sd15 import SD15, save_rgb

DEFAULT_NEGATIVE = ("lowres, bad anatomy, worst quality, low quality, "
                    "jpeg artifacts, blurry, watermark, text")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--cfg", type=float, default=None)
    a = ap.parse_args()

    with open(a.sheet, encoding="utf-8") as f:
        sheet = json.load(f)
    os.makedirs(a.out, exist_ok=True)
    default_size = sheet.get("size", [768, 448])
    default_steps = a.steps or int(sheet.get("steps", 26))
    default_cfg = a.cfg if a.cfg is not None else float(sheet.get("cfg", 7.5))
    negative = sheet.get("negative", DEFAULT_NEGATIVE)

    manifest = []
    sd = None
    for entry in sheet["keys"]:
        dest = os.path.join(a.out, entry["file"])
        prompt, seed = prompt_for(entry, sheet)
        size = entry.get("size", default_size)
        steps = int(entry.get("steps", default_steps))
        cfg = float(entry.get("cfg", default_cfg))
        if os.path.exists(dest) and not a.force:
            print(f"skip  {entry['file']} (exists; use --force to regenerate)",
                  flush=True)
            manifest.append({"file": entry["file"], "prompt": prompt,
                             "negative": negative, "seed": seed,
                             "size": list(size), "steps": steps, "cfg": cfg,
                             "skipped": True})
            continue
        if sd is None:
            sd = SD15()
        t0 = time.time()
        rgb, stats = sd.txt2img(prompt, negative, steps=steps, cfg=cfg,
                                size=tuple(size), seed=seed)
        save_rgb(dest, rgb)
        stats["file"] = entry["file"]
        stats["wall_s"] = round(time.time() - t0, 1)
        manifest.append(stats)
        print(f"{entry['file']:16} seed {seed}  {stats['wall_s']:.1f}s  "
              f"unet/step {stats['unet_per_step_s']:.2f}s", flush=True)

    with open(os.path.join(a.out, "keys.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("keys sheet complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
