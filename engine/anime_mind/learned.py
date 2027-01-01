"""Learned visual-quality critic (pure NumPy, no PyTorch).

This is the project's small supervised-ML component. It learns from labelled
data how image quality changes under known degradations (blur, noise,
downscale, brightness, contrast, saturation, JPEG, fade) and turns a key or
rendered shot into:

* a continuous quality estimate (ridge regression, 0..1), and
* a pass/fail probability (L2-regularised logistic regression).

Both models are trained from scratch with NumPy (closed-form ridge and batch
gradient-descent logistic regression) on deterministic features extracted
from the image, so the whole technique runs on the same CPU-only stack as the
rest of ANIME-MIND. It is supervised learning on synthetic degradation labels,
not reinforcement learning and not fine-tuning of the ONNX generators.

    from anime_mind.learned import CriticModel, extract_features
    model = CriticModel().fit([rgb_key_a, rgb_key_b])
    model.predict_image(rgb_key_a)   # {'quality': ..., 'pass_prob': ..., 'pass': True}

The trained model serialises to plain JSON (see ``CriticModel.save``).
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

FEATURE_NAMES = (
    "lum_mean",
    "lum_std",
    "contrast",
    "sat_mean",
    "sat_std",
    "edge_density",
    "colorfulness",
    "warmth",
    "entropy",
    "dark_frac",
    "bright_frac",
    "sharpness",
)

DEGRADATIONS = (
    "blur",
    "noise",
    "downscale",
    "brighten",
    "darken",
    "contrast",
    "saturation",
    "jpeg",
    "fade",
)

# Operations applied together (scaled by the same severity) to build the
# critic's training set. Using a composite degradation makes the latent
# quality label monotonic in several image features at once, which is what
# the linear critic learns.
COMPOSITE_OPS = (
    "blur",
    "noise",
    "downscale",
    "contrast",
    "saturation",
    "jpeg",
    "fade",
)

MODEL_FORMAT = "anime-mind-critic"
MODEL_VERSION = 1


def _unit_rgb(img) -> np.ndarray:
    """Return float64 HxWx3 RGB in 0..1 from uint8/float RGB or grayscale."""
    a = np.asarray(img)
    if a.size == 0:
        raise ValueError("empty image")
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    elif a.ndim == 3 and a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    elif a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"expected 2D or HxWx3 image, got shape {a.shape}")
    if np.issubdtype(a.dtype, np.integer):
        a = a.astype(np.float64) / 255.0
    else:
        a = a.astype(np.float64)
    return np.clip(a, 0.0, 1.0)


def _uint8_rgb(img) -> np.ndarray:
    a = np.asarray(img)
    if a.size == 0:
        raise ValueError("empty image")
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    elif a.ndim == 3 and a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    elif a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"expected 2D or HxWx3 image, got shape {a.shape}")
    if np.issubdtype(a.dtype, np.integer):
        return np.clip(a, 0, 255).astype(np.uint8)
    return np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)


def extract_features(img) -> np.ndarray:
    """Extract the 12 critic features from an RGB image (see FEATURE_NAMES)."""
    rgb = _unit_rgb(img)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    lum_mean = float(lum.mean())
    lum_std = float(lum.std())
    p5, p95 = np.percentile(lum, [5.0, 95.0])
    contrast = float(p95 - p5)

    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    sat = np.where(cmax > 1e-8, (cmax - cmin) / np.maximum(cmax, 1e-8), 0.0)
    sat_mean = float(sat.mean())
    sat_std = float(sat.std())

    gray32 = lum.astype(np.float32)
    gx = cv2.Sobel(gray32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray32, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge_density = float((mag > 0.10).mean())
    lap = cv2.Laplacian(gray32, cv2.CV_32F)
    sharpness = float(np.log1p(max(float(lap.var()), 0.0)))

    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2)
        + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )
    warmth = float((r - b).mean())

    hist, _ = np.histogram(lum, bins=32, range=(0.0, 1.0))
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    nz = p[p > 0]
    entropy = float(-(nz * np.log2(nz)).sum() / np.log2(32.0))
    dark_frac = float((lum < 0.10).mean())
    bright_frac = float((lum > 0.90).mean())

    return np.array(
        [
            lum_mean, lum_std, contrast, sat_mean, sat_std, edge_density,
            colorfulness, warmth, entropy, dark_frac, bright_frac, sharpness,
        ],
        dtype=np.float64,
    )


def _validate_kind(kind: str) -> None:
    if kind not in DEGRADATIONS:
        raise ValueError(f"unknown degradation {kind!r}; expected one of {DEGRADATIONS}")


def degrade_image(img, kind: str, severity: float, rng=None) -> np.ndarray:
    """Apply a deterministic degradation of given severity (0..1) to RGB uint8.

    severity 0 is an exact no-op; kind must be one of DEGRADATIONS.
    """
    _validate_kind(kind)
    sev = float(np.clip(severity, 0.0, 1.0))
    a = _uint8_rgb(img)
    if sev <= 0.0:
        return a.copy()
    if rng is None:
        rng = np.random.default_rng(0)

    if kind == "blur":
        sigma = sev * 6.0
        k = int(round(sigma * 3)) * 2 + 1
        k = max(3, min(k, 41))
        out = cv2.GaussianBlur(a, (k, k), sigma)
    elif kind == "noise":
        f = a.astype(np.float64) + rng.normal(0.0, sev * 80.0, size=a.shape)
        out = np.clip(f, 0, 255).astype(np.uint8)
    elif kind == "downscale":
        h, w = a.shape[:2]
        factor = max(0.05, 1.0 - 0.9 * sev)
        small = (max(1, int(round(w * factor))), max(1, int(round(h * factor))))
        tmp = cv2.resize(a, small, interpolation=cv2.INTER_AREA)
        out = cv2.resize(tmp, (w, h), interpolation=cv2.INTER_LINEAR)
    elif kind == "brighten":
        gain = 1.0 + sev * 2.5
        out = np.clip(a.astype(np.float64) * gain, 0, 255).astype(np.uint8)
    elif kind == "darken":
        gain = max(0.0, 1.0 - sev * 0.95)
        out = np.clip(a.astype(np.float64) * gain, 0, 255).astype(np.uint8)
    elif kind == "contrast":
        f = (a.astype(np.float64) - 127.5) * (1.0 + sev * 2.5) + 127.5
        out = np.clip(f, 0, 255).astype(np.uint8)
    elif kind == "saturation":
        gray = (0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2])
        f = a.astype(np.float64) * (1.0 - sev) + gray[:, :, None] * sev
        out = np.clip(f, 0, 255).astype(np.uint8)
    elif kind == "jpeg":
        quality = int(round(95 - sev * 90))
        quality = max(1, min(100, quality))
        ok, buf = cv2.imencode(".jpg", a, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise ValueError("jpeg encode failed")
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if out is None:
            raise ValueError("jpeg decode failed")
        out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    else:  # fade
        f = a.astype(np.float64) * (1.0 - sev) + 255.0 * sev
        out = np.clip(f, 0, 255).astype(np.uint8)
    return out


def degrade_composite(img, severity: float, ops=None, rng=None) -> np.ndarray:
    """Apply every operation in ops scaled by one shared severity (0..1)."""
    sev = float(np.clip(severity, 0.0, 1.0))
    a = _uint8_rgb(img)
    if sev <= 0.0:
        return a.copy()
    if rng is None:
        rng = np.random.default_rng(0)
    ops = tuple(ops) if ops else COMPOSITE_OPS
    out = a
    for kind in ops:
        _validate_kind(kind)
        out = degrade_image(out, kind, sev, rng)
    return out


class Standardizer:
    """Zero-mean unit-variance feature scaling with safe constant features."""

    def __init__(self, mean=None, scale=None):
        self.mean_ = None if mean is None else np.asarray(mean, dtype=np.float64)
        self.scale_ = None if scale is None else np.asarray(scale, dtype=np.float64)

    def fit(self, X) -> "Standardizer":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array")
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std < 1e-9, 1.0, std)
        return self

    def transform(self, X) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Standardizer is not fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.mean_.shape[0]:
            raise ValueError(f"expected (*, {self.mean_.shape[0]}) features")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Standardizer is not fitted")
        Z = np.asarray(Z, dtype=np.float64)
        return Z * self.scale_ + self.mean_

    def to_dict(self) -> dict:
        return {"mean": self.mean_.tolist(), "scale": self.scale_.tolist()}

    @classmethod
    def from_dict(cls, d) -> "Standardizer":
        mean = np.asarray(d["mean"], dtype=np.float64)
        scale = np.asarray(d["scale"], dtype=np.float64)
        if mean.ndim != 1 or scale.shape != mean.shape or mean.size == 0:
            raise ValueError("invalid standardizer")
        if np.any(scale <= 0) or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
            raise ValueError("invalid standardizer values")
        return cls(mean, scale)


class RidgeRegressor:
    """Closed-form L2 ridge regression with an intercept."""

    def __init__(self, alpha: float = 1.0):
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha = float(alpha)
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X, y) -> "RidgeRegressor":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (n, m) and y must be (n,)")
        xm = X.mean(axis=0)
        ym = float(y.mean())
        Xc = X - xm
        yc = y - ym
        A = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
        w = np.linalg.solve(A, Xc.T @ yc)
        self.coef_ = w
        self.intercept_ = ym - float(xm @ w)
        return self

    def predict(self, X) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("RidgeRegressor is not fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.coef_.shape[0]:
            raise ValueError("feature count mismatch")
        return X @ self.coef_ + self.intercept_

    def mae(self, X, y) -> float:
        y = np.asarray(y, dtype=np.float64).ravel()
        return float(np.mean(np.abs(self.predict(X) - y)))

    def score(self, X, y) -> float:
        y = np.asarray(y, dtype=np.float64).ravel()
        pred = self.predict(X)
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot <= 1e-15:
            return 1.0 if ss_res <= 1e-15 else 0.0
        return 1.0 - ss_res / ss_tot

    def feature_importance(self) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("RidgeRegressor is not fitted")
        a = np.abs(self.coef_)
        s = float(a.sum())
        return a / s if s > 1e-15 else np.zeros_like(a)

    def to_dict(self) -> dict:
        return {"coef": self.coef_.tolist(), "intercept": float(self.intercept_),
                "alpha": self.alpha}

    @classmethod
    def from_dict(cls, d) -> "RidgeRegressor":
        coef = np.asarray(d["coef"], dtype=np.float64)
        if coef.ndim != 1 or coef.size == 0 or not np.all(np.isfinite(coef)):
            raise ValueError("invalid ridge coef")
        m = cls(float(d.get("alpha", 1.0)))
        m.coef_ = coef
        m.intercept_ = float(d["intercept"])
        return m


def _sigmoid(z):
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


class LogisticRegression:
    """Binary L2 logistic regression fitted with batch gradient descent."""

    def __init__(self, lr: float = 0.5, l2: float = 0.01, epochs: int = 400):
        if lr <= 0 or l2 < 0 or epochs <= 0:
            raise ValueError("lr>0, l2>=0, epochs>0 required")
        self.lr = float(lr)
        self.l2 = float(l2)
        self.epochs = int(epochs)
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X, y) -> "LogisticRegression":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (n, m) and y must be (n,)")
        if np.any((y != 0) & (y != 1)):
            raise ValueError("labels must be 0 or 1")
        n, m = X.shape
        w = np.zeros(m, dtype=np.float64)
        b = 0.0
        for _ in range(self.epochs):
            p = _sigmoid(X @ w + b)
            diff = p - y
            gw = X.T @ diff / n + self.l2 * w
            gb = float(diff.mean())
            w -= self.lr * gw
            b -= self.lr * gb
        self.coef_ = w
        self.intercept_ = float(b)
        return self

    def decision_function(self, X) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("LogisticRegression is not fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.coef_.shape[0]:
            raise ValueError("feature count mismatch")
        return X @ self.coef_ + self.intercept_

    def predict_proba(self, X) -> np.ndarray:
        p = _sigmoid(self.decision_function(X))
        return np.stack([1.0 - p, p], axis=1)

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) >= 0.0).astype(int)

    def accuracy(self, X, y) -> float:
        y = np.asarray(y).ravel().astype(int)
        return float(np.mean(self.predict(X) == y))

    def log_loss(self, X, y) -> float:
        y = np.asarray(y, dtype=np.float64).ravel()
        p = np.clip(self.predict_proba(X)[:, 1], 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    def feature_importance(self) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("LogisticRegression is not fitted")
        a = np.abs(self.coef_)
        s = float(a.sum())
        return a / s if s > 1e-15 else np.zeros_like(a)

    def to_dict(self) -> dict:
        return {"coef": self.coef_.tolist(), "intercept": float(self.intercept_),
                "lr": self.lr, "l2": self.l2, "epochs": self.epochs}

    @classmethod
    def from_dict(cls, d) -> "LogisticRegression":
        coef = np.asarray(d["coef"], dtype=np.float64)
        if coef.ndim != 1 or coef.size == 0 or not np.all(np.isfinite(coef)):
            raise ValueError("invalid logistic coef")
        m = cls(float(d.get("lr", 0.5)), float(d.get("l2", 0.01)), int(d.get("epochs", 400)))
        m.coef_ = coef
        m.intercept_ = float(d["intercept"])
        return m


def synthetic_dataset(images, samples_per_image: int = 24, seed: int = 0, kinds=None,
                      quality_threshold: float = 0.5):
    """Build a deterministic labelled degradation dataset from RGB images.

    With ``kinds=None`` each sample is a composite degradation of all
    COMPOSITE_OPS at one shared severity. With explicit ``kinds`` each
    degraded sample picks one kind from that list. Returns
    (X, quality, labels, meta) where quality = 1 - severity and
    labels = quality >= quality_threshold.
    """
    if samples_per_image < 1:
        raise ValueError("samples_per_image must be >= 1")
    if kinds is not None:
        kinds = tuple(kinds)
        for k in kinds:
            _validate_kind(k)
    rng = np.random.default_rng(int(seed))
    X, yq, yl, meta = [], [], [], []
    for img in images:
        base = _uint8_rgb(img)
        for i in range(samples_per_image):
            if i == 0:
                kind, sev, deg = "none", 0.0, base
            elif kinds is None:
                kind = "composite"
                sev = float(rng.uniform(0.05, 0.95))
                deg = degrade_composite(base, sev, COMPOSITE_OPS, rng)
            else:
                kind = kinds[int(rng.integers(0, len(kinds)))]
                sev = float(rng.uniform(0.05, 0.95))
                deg = degrade_image(base, kind, sev, rng)
            X.append(extract_features(deg))
            q = 1.0 - sev
            yq.append(q)
            yl.append(int(q >= quality_threshold))
            meta.append({"kind": kind, "severity": round(sev, 6)})
    return (np.asarray(X, dtype=np.float64), np.asarray(yq, dtype=np.float64),
            np.asarray(yl, dtype=int), meta)


class CriticModel:
    """Standardised ridge quality regressor + logistic pass classifier."""

    def __init__(self, ridge_alpha: float = 1.0, l2: float = 0.01, lr: float = 0.5,
                 epochs: int = 400, samples_per_image: int = 24, seed: int = 7,
                 test_frac: float = 0.25, kinds=None):
        if not (0.0 < test_frac < 1.0):
            raise ValueError("test_frac must be in (0, 1)")
        self.ridge_alpha = float(ridge_alpha)
        self.l2 = float(l2)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.samples_per_image = int(samples_per_image)
        self.seed = int(seed)
        self.test_frac = float(test_frac)
        self.kinds = tuple(kinds) if kinds else None
        self.standardizer = Standardizer()
        self.ridge = RidgeRegressor(ridge_alpha)
        self.logistic = LogisticRegression(lr, l2, epochs)
        self.metrics: dict = {}
        self.metadata: dict = {}

    def fit(self, images) -> "CriticModel":
        images = list(images)
        if not images:
            raise ValueError("at least one image is required")
        X, yq, yl, meta = synthetic_dataset(
            images, self.samples_per_image, self.seed, self.kinds)
        if len(set(yl.tolist())) < 2:
            raise ValueError("dataset has only one class; lower samples or change kinds")
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(X))
        n_test = max(1, int(round(len(X) * self.test_frac)))
        test_idx, train_idx = order[:n_test], order[n_test:]
        if len(train_idx) < 2:
            raise ValueError("not enough training samples")
        Xtr, Xte = X[train_idx], X[test_idx]
        Ztr = self.standardizer.fit_transform(Xtr)
        Zte = self.standardizer.transform(Xte)
        self.ridge = RidgeRegressor(self.ridge_alpha).fit(Ztr, yq[train_idx])
        self.logistic = LogisticRegression(self.lr, self.l2, self.epochs).fit(
            Ztr, yl[train_idx])
        self.metrics = {
            "ridge_r2": round(self.ridge.score(Zte, yq[test_idx]), 6),
            "ridge_mae": round(self.ridge.mae(Zte, yq[test_idx]), 6),
            "clf_accuracy": round(self.logistic.accuracy(Zte, yl[test_idx]), 6),
            "clf_logloss": round(self.logistic.log_loss(Zte, yl[test_idx]), 6),
            "train_r2": round(self.ridge.score(Ztr, yq[train_idx]), 6),
            "train_accuracy": round(self.logistic.accuracy(Ztr, yl[train_idx]), 6),
        }
        self.metadata = {
            "images": len(images),
            "samples": int(len(X)),
            "train": int(len(train_idx)),
            "test": int(n_test),
            "samples_per_image": self.samples_per_image,
            "seed": self.seed,
            "test_frac": self.test_frac,
            "kinds": list(self.kinds) if self.kinds is not None else list(COMPOSITE_OPS),
            "composite": self.kinds is None,
            "quality_threshold": 0.5,
        }
        return self

    def predict_features(self, X) -> dict:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        Z = self.standardizer.transform(X)
        q = np.clip(self.ridge.predict(Z), 0.0, 1.0)
        p = self.logistic.predict_proba(Z)[:, 1]
        return {
            "quality": float(q[0]),
            "pass_prob": float(p[0]),
            "pass": bool(p[0] >= 0.5),
        }

    def predict_image(self, img) -> dict:
        return self.predict_features(extract_features(img))

    def feature_importance(self) -> dict:
        imp = self.ridge.feature_importance()
        return {n: round(float(v), 6) for n, v in zip(FEATURE_NAMES, imp)}

    def report(self) -> dict:
        return {
            "format": MODEL_FORMAT,
            "version": MODEL_VERSION,
            "features": list(FEATURE_NAMES),
            "metrics": dict(self.metrics),
            "metadata": dict(self.metadata),
            "ridge_importance": self.feature_importance(),
        }

    def to_dict(self) -> dict:
        return {
            "format": MODEL_FORMAT,
            "version": MODEL_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "standardizer": self.standardizer.to_dict(),
            "ridge": self.ridge.to_dict(),
            "logistic": self.logistic.to_dict(),
            "metrics": dict(self.metrics),
            "metadata": dict(self.metadata),
            "ridge_importance": self.feature_importance(),
        }

    @classmethod
    def from_dict(cls, d) -> "CriticModel":
        if not isinstance(d, dict) or d.get("format") != MODEL_FORMAT:
            raise ValueError("not an anime-mind critic model")
        if d.get("version") != MODEL_VERSION:
            raise ValueError(f"unsupported model version {d.get('version')!r}")
        if tuple(d.get("feature_names", ())) != FEATURE_NAMES:
            raise ValueError("feature names do not match this build")
        m = cls()
        m.standardizer = Standardizer.from_dict(d["standardizer"])
        m.ridge = RidgeRegressor.from_dict(d["ridge"])
        m.logistic = LogisticRegression.from_dict(d["logistic"])
        if m.ridge.coef_.shape[0] != len(FEATURE_NAMES) or m.logistic.coef_.shape[0] != len(FEATURE_NAMES):
            raise ValueError("model weight length mismatch")
        m.metrics = dict(d.get("metrics", {}))
        m.metadata = dict(d.get("metadata", {}))
        return m

    def save(self, path: str) -> None:
        path = os.path.abspath(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.to_dict(), f, indent=2)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "CriticModel":
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, encoding="utf-8") as f:
            try:
                d = json.load(f)
            except json.JSONDecodeError as exc:
                raise ValueError(f"corrupt model JSON: {exc}") from exc
        return cls.from_dict(d)


def load_images(paths) -> list:
    """Read RGB uint8 images from paths; raise ValueError on unreadable files."""
    out = []
    for p in paths:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"cannot read image {p}")
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return out
