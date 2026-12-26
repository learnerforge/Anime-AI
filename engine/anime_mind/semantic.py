"""Scene regions from a semantic segmenter (SegFormer-B0, ADE20K, ONNX).

The depth model is a figure-ground separator on anime keys, not a scene
reconstructor: on the build machine it emits a hard zero for 48-67% of the
frame, which is every pixel past the middle ground. A band split of that field
produces one flat far plate, and a flat far plate does not parallax.

Segmentation supplies the structure depth cannot: sky is a region, the built
band is a region, the ground is a region. Each region then gets one nearness
value -- measured from the depth model where it is informative, taken from a
class prior where it is not -- and the plate split happens on *region
boundaries*, so no plate ever cuts an object in half.

Model: `Xenova/segformer-b0-finetuned-ade-512-512` -> `onnx/model_fp16.onnx`,
7.6 MB, 150 ADE20K classes, weights from `nvidia/segformer-b0-finetuned-ade-512-512`.
Measured on the build machine: 0.7-2.1 s warm at 1280x720 on DirectML.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_MODEL = r"E:\am\models\segformer-ade-b0\onnx\model_fp16.onnx"
DEFAULT_CFG = r"E:\am\models\segformer-ade-b0\config.json"
CITY_CFG = r"E:\am\models\segformer-city-b0\config.json"

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# Nominal nearness per ADE20K class: 0 = the horizon, 1 = at the camera.
# These are *ordering* priors, not distances. They are only used to place a
# region inside the gap the depth model leaves empty, and are scaled into that
# gap by `far_span()`, so their absolute value never matters.
PRIOR: dict[str, float] = {
    "sky": 0.00, "airplane": 0.02, "mountain": 0.04, "sea": 0.05,
    "water": 0.06, "lake": 0.06, "river": 0.06, "waterfall": 0.05,
    "ship": 0.04, "land": 0.06, "hill": 0.08, "runway": 0.08,
    "field": 0.10, "sand": 0.10, "dirt track": 0.12, "skyscraper": 0.10,
    "tower": 0.10, "house": 0.14, "building": 0.14, "hovel": 0.15,
    "grandstand": 0.16, "pier": 0.16, "fountain": 0.16, "bridge": 0.18,
    "boat": 0.10, "earth": 0.18, "tree": 0.16, "palm": 0.16,
    "grass": 0.20, "rock": 0.22, "road": 0.20, "path": 0.22,
    "sidewalk": 0.24, "stairs": 0.26, "stairway": 0.26, "step": 0.28,
    "plant": 0.30, "flower": 0.30, "wall": 0.30, "windowpane": 0.30,
    "fence": 0.34, "column": 0.34, "railing": 0.38, "bannister": 0.40,
    "base": 0.32, "ceiling": 0.40, "door": 0.40, "curtain": 0.38,
    "blind": 0.36, "awning": 0.40, "canopy": 0.40, "painting": 0.35,
    "poster": 0.35, "pole": 0.42, "signboard": 0.44, "streetlight": 0.45,
    "floor": 0.45, "bus": 0.48, "truck": 0.48, "van": 0.48, "car": 0.50,
    "lamp": 0.50, "screen": 0.50, "television receiver": 0.50,
    "monitor": 0.50, "computer": 0.50, "glass": 0.50, "book": 0.52,
    "bottle": 0.52, "pot": 0.50, "vase": 0.50, "tray": 0.50,
    "plate": 0.50, "kitchen island": 0.54, "table": 0.55, "desk": 0.55,
    "shelf": 0.55, "cabinet": 0.55, "counter": 0.55, "countertop": 0.55,
    "bench": 0.55, "wardrobe": 0.56, "refrigerator": 0.56, "stove": 0.56,
    "bathtub": 0.58, "toilet": 0.58, "sink": 0.58, "sofa": 0.60,
    "bed": 0.60, "chair": 0.60, "stool": 0.60, "bicycle": 0.62,
    "minibike": 0.62, "plaything": 0.60, "bag": 0.60, "animal": 0.75,
    "person": 0.80, "apparel": 0.80,
}
DEFAULT_PRIOR = 0.45


def prior_for(name: str) -> float:
    base = name.strip().split("+")[0].strip().rstrip("+").strip()
    return PRIOR.get(base, DEFAULT_PRIOR)


class SegFormer:
    def __init__(self, model_path: str | None = None, cfg_path: str | None = None,
                 providers: list[str] | None = None):
        self.model_path = model_path or DEFAULT_MODEL
        self.cfg_path = cfg_path or (DEFAULT_CFG if self.model_path == DEFAULT_MODEL
                                     else CITY_CFG)
        self.labels = {int(k): v for k, v in
                       json.load(open(self.cfg_path, encoding="utf-8"))["id2label"].items()}
        if providers is None:
            avail = ort.get_available_providers()
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"] \
                if "DmlExecutionProvider" in avail else ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(self.model_path, so, providers=providers)
        self.in_name = self.session.get_inputs()[0].name
        self.out_name = self.session.get_outputs()[0].name
        self.providers = self.session.get_providers()

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        """Return a uint8 label map at the input's resolution."""
        h, w = bgr.shape[:2]
        nh = max(32, int(round(h / 32)) * 32)
        nw = max(32, int(round(w / 32)) * 32)
        x = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        logits = self.session.run([self.out_name], {self.in_name: x})[0]
        lab = logits[0].argmax(0).astype(np.uint8)
        return cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)


def informative(disp: np.ndarray) -> np.ndarray:
    """Where the depth model actually measured something."""
    return disp > 1e-6


def far_span(disp: np.ndarray, valid: np.ndarray | None = None,
             ceiling: float = 0.25) -> float:
    """Nearness room below the *nearest measured region*.

    The depth model clamps at zero, so everything past the mid-ground shares one
    value and cannot be separated by depth at all. The class priors are scaled
    into the gap between that floor and the closest region the model actually
    measured, so the ordering inside the unmeasured far field survives and no
    invented region can leapfrog a measured one. A ceiling keeps "sky" far even
    in a frame where everything measured is close.
    """
    inf = informative(disp) if valid is None else (informative(disp) & valid)
    if inf.sum() < 64:
        return min(0.12, ceiling)
    return float(min(np.percentile(disp[inf], 10), ceiling))


class Region:
    """One semantic area, with the nearness field it contributed."""

    __slots__ = ("name", "mask", "nearness", "coverage", "confidence", "soft")

    def __init__(self, name: str, mask: np.ndarray, nearness: float,
                 coverage: float, confidence: float,
                 soft: np.ndarray | None = None):
        self.name = name
        self.mask = mask
        self.nearness = nearness
        self.coverage = coverage
        self.confidence = confidence
        self.soft = soft        # optional float alpha, used instead of `mask`

    def __repr__(self) -> str:
        return (f"Region({self.name!r}, nearness={self.nearness:.3f}, "
                f"coverage={self.coverage:.3f}, confidence={self.confidence:.2f})")


def nearness_of(name: str, conf: float, measured: float, floor: float) -> float:
    """Nearness for one region: measured where the depth is informative, a class
    prior inside the unmeasured far field otherwise, blended by coverage."""
    prior_n = min(1.0, prior_for(name) / 0.8) * floor
    w = min(1.0, conf / 0.35)
    return w * measured + (1.0 - w) * prior_n


def regions(labels: np.ndarray, disp: np.ndarray, names: dict[int, str] | None = None,
            subject: np.ndarray | None = None, min_area: float = 0.002,
            max_regions: int = 6, confidence: float = 0.35,
            floor_cap: float = 0.25) -> tuple[list[Region], np.ndarray]:
    """Group the label map into at most `max_regions` semantic plates.

    Returns the regions and a full-frame nearness field: each pixel carries the
    nearness of the region it belongs to, so the compositor's depth (and the fog
    built from it) is consistent with the parallax the plates get.

    Connected components, not raw labels: two separate buildings at different
    distances are two plates. Components below `min_area` are merged into their
    nearest neighbour rather than becoming plates of their own.

    Regions the depth model could not measure are ordered by class prior inside
    the gap between zero and the nearest *measured region*, so "sky" stays
    behind "city" behind "roof" on a frame the model clamps flat.
    """
    names = names or {}
    h, w = labels.shape
    npix = float(h * w)
    inf = informative(disp)

    keep_subject = None
    soft_subject = None
    guard = None
    if subject is not None:
        m = np.clip(subject, 0.0, 1.0)
        if 0.015 <= float((m > 0.5).mean()) <= 0.92:
            keep_subject = m > 0.5
            soft_subject = m
            # Regions must not stop at the matte's exact edge: thin hair and
            # anti-aliased rims fall below the threshold on one side only, so
            # the plate behind keeps a few sharp pixels of the subject and
            # drags them along. A dilated weak-threshold core removes the rim
            # without changing the subject plate itself.
            r = max(3, int(round(min(h, w) / 180)))
            guard = cv2.dilate((m > 0.1).astype(np.uint8),
                               np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0

    comps: list[list] = []          # [name, mask, area, confidence, median]
    counts = np.bincount(labels.reshape(-1).astype(np.int64), minlength=256)

    def component(name: str, mask: np.ndarray) -> None:
        area = float(mask.sum())
        if area <= 0:
            return
        conf = float(inf[mask].mean())
        med = float(np.median(disp[mask][inf[mask]])) if conf > 0 else 0.0
        comps.append([name, mask, area, conf, med])

    for k in np.unique(labels):
        if counts[k] < min_area * npix:
            continue
        mask = labels == int(k)
        if guard is not None:
            mask &= ~guard
        if mask.sum() < min_area * npix:
            continue
        name = names.get(int(k), str(int(k)))
        if mask.all():
            component(name, mask)
            continue
        n, conn, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=4)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area * npix:
                continue
            component(name, conn == i)

    if not comps and keep_subject is None:
        return [], np.zeros((h, w), np.float32)

    measured = [c[4] for c in comps if c[3] >= confidence]
    floor = 0.9 * min(measured) if measured else far_span(
        disp, ~keep_subject if keep_subject is not None else None)
    floor = float(min(floor, floor_cap))

    field = np.zeros((h, w), np.float32)
    entry: list[list] = []   # [nearness, name, mask, confidence, area, parts, soft]
    for name, mask, area, conf, med in comps:
        n = nearness_of(name, conf, med, floor)
        wgt = min(1.0, conf / confidence)
        field[mask] = np.where(inf[mask], wgt * disp[mask] + (1.0 - wgt) * n, n)
        entry.append([float(field[mask].mean()), name, mask, conf, area, 1, None])

    if keep_subject is not None:
        mask = keep_subject
        conf = float(inf[mask].mean())
        n = float(np.median(disp[mask][inf[mask]])) if conf > 0 else 0.6
        field[mask] = np.where(inf[mask], disp[mask], np.float32(n))
        entry.append([float(field[mask].mean()), "subject", mask, conf,
                      float(mask.sum()), 1, soft_subject])

    entry.sort(key=lambda e: e[0])
    while len(entry) > max_regions:
        gaps = [entry[i + 1][0] - entry[i][0] for i in range(len(entry) - 1)]
        i = int(np.argmin(gaps))
        a, b = entry[i], entry[i + 1]
        area = a[4] + b[4]
        big = a if a[2].sum() >= b[2].sum() else b
        entry[i:i + 2] = [[(a[0] * a[4] + b[0] * b[4]) / area,
                           big[1], a[2] | b[2],
                           (a[3] * a[4] + b[3] * b[4]) / area,
                           area, a[5] + b[5],
                           a[6] if a[6] is not None else b[6]]]

    covered = np.zeros((h, w), bool)
    for e in entry:
        covered |= e[2]
    if not covered.all():
        # Pixels in dropped components take the median of the kept field: they
        # are drawn by the backplate, and a plausible far value beats a hole.
        field[~covered] = np.float32(np.median(field[covered]) if covered.any()
                                     else floor * 0.5)

    out = []
    used: set[str] = set()
    for e in entry:
        name = e[1] if e[5] == 1 else f"{e[1]}+{e[5] - 1}"
        if name in used:
            # Separate components of one class (or a merged group colliding with
            # one) must still be distinguishable in reports and plate lists.
            base, k = name, 1
            while f"{base}+{k}" in used:
                k += 1
            name = f"{base}+{k}"
        used.add(name)
        out.append(Region(name=name, mask=e[2], nearness=e[0],
                          coverage=e[4] / npix, confidence=e[3], soft=e[6]))
    return out, field
