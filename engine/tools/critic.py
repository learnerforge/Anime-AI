"""Train and run the learned visual-quality critic (pure NumPy, no PyTorch).

    python engine/tools/critic.py train --images E:/am/work/gen E:/am/work/random
    python engine/tools/critic.py report --model E:/am/work/critic/critic_model.json
    python engine/tools/critic.py score --model E:/am/work/critic/critic_model.json ^
        --image E:/am/work/gen/sc_rooftop.png

The critic is a small supervised model: ridge regression predicts a 0..1
quality score and logistic regression predicts pass probability, trained on
deterministic synthetic degradations of the supplied images with the known
severity as the label. See ``anime_mind/learned.py`` for the features and
algorithms. The model is stored as JSON and can be used without any GPU.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anime_mind.learned import CriticModel, extract_features, load_images

DEFAULT_MODEL = r"E:\am\work\critic\critic_model.json"
DEFAULT_IMAGES = [r"E:\am\work\gen", r"E:\am\work\random"]


def _expand_images(paths) -> list[str]:
    out: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
                for f in sorted(glob.glob(os.path.join(p, ext))):
                    if not os.path.basename(f).lower().startswith("sheet"):
                        out.append(f)
        else:
            out.append(p)
    return out


def _cmd_train(a) -> int:
    paths = _expand_images(a.images)
    if not paths:
        print("no images found in:", a.images)
        return 2
    images = load_images(paths)
    model = CriticModel(
        ridge_alpha=a.alpha, l2=a.l2, lr=a.lr, epochs=a.epochs,
        samples_per_image=a.samples, seed=a.seed, test_frac=a.test_frac,
    ).fit(images)
    model.save(a.out)
    report = model.report()
    report["model"] = os.path.abspath(a.out)
    report["images_used"] = [os.path.basename(p) for p in paths]
    print(json.dumps(report, indent=2))
    return 0


def _load(a) -> CriticModel:
    return CriticModel.load(a.model)


def _cmd_report(a) -> int:
    model = _load(a)
    print(json.dumps(model.report(), indent=2))
    return 0


def _cmd_score(a) -> int:
    model = _load(a)
    rows = []
    for p in _expand_images(a.image):
        img = load_images([p])[0]
        if a.features:
            feats = extract_features(img)
            pred = model.predict_features(feats)
            pred["features"] = {k: round(float(v), 6) for k, v in
                                zip(model.report()["features"], feats)}
        else:
            pred = model.predict_image(img)
        for k in ("quality", "pass_prob"):
            pred[k] = round(pred[k], 6)
        pred["image"] = p
        rows.append(pred)
    print(json.dumps(rows if len(rows) != 1 else rows[0], indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a critic from image files/directories")
    t.add_argument("--images", nargs="+", default=DEFAULT_IMAGES)
    t.add_argument("--out", default=DEFAULT_MODEL)
    t.add_argument("--samples", type=int, default=24, help="degraded samples per image")
    t.add_argument("--seed", type=int, default=7)
    t.add_argument("--test-frac", type=float, default=0.25)
    t.add_argument("--alpha", type=float, default=1.0, help="ridge L2 strength")
    t.add_argument("--l2", type=float, default=0.01, help="logistic L2 strength")
    t.add_argument("--lr", type=float, default=0.5)
    t.add_argument("--epochs", type=int, default=400)
    t.set_defaults(fn=_cmd_train)

    r = sub.add_parser("report", help="print model metrics and feature importance")
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.set_defaults(fn=_cmd_report)

    s = sub.add_parser("score", help="score one or more images")
    s.add_argument("--model", default=DEFAULT_MODEL)
    s.add_argument("--image", nargs="+", required=True)
    s.add_argument("--features", action="store_true", help="include feature values")
    s.set_defaults(fn=_cmd_score)

    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
