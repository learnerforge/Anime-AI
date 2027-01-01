"""ML critic cases: learned visual-quality model, degradations and CLI.

Synthetic cases need only NumPy/OpenCV and train tiny models on generated
images (fast). Real cases use the trained critic model on the five real keys
under E:\\am. Imported by testcases.py.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2
import numpy as np

from testcases import ENGINE, HERE, REPO, Skip, case, need

CRITIC_CLI = os.path.join(HERE, "critic.py")
REAL_MODEL = r"E:\am\work\critic\critic_model.json"
REAL_KEYS = [os.path.join(r"E:\am\work\gen", f) for f in
             ("sc_road.png", "sc_station.png", "sc_classroom.png", "sc_rooftop.png")]
REAL_KEYS.append(r"E:\am\work\random\rand_39861.png")


def _close(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


def _gradient(h=32, w=48):
    x = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    r = np.broadcast_to(x, (h, w))
    g = np.broadcast_to(y, (h, w))
    b = np.full((h, w), 128.0, np.float32)
    return np.clip(np.stack([r, g, b], axis=2), 0, 255).astype(np.uint8)


def _checker(h=32, w=48):
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((xx // 4 + yy // 4) % 2).astype(np.float64)
    rgb = np.stack([m * 255, (1 - m) * 255, np.full_like(m, 90)], axis=2)
    return rgb.astype(np.uint8)


def _color(h=32, w=48):
    img = _gradient(h, w).astype(np.float32)
    img[:, :w // 2, 0] = 240
    img[:, :w // 2, 2] = 20
    img[:, w // 2:, 2] = 220
    return np.clip(img, 0, 255).astype(np.uint8)


def _train_small():
    from anime_mind.learned import CriticModel
    imgs = [_gradient(), _checker(), _color()]
    return CriticModel(samples_per_image=12, seed=3, test_frac=0.25).fit(imgs)


# ------------------------------------------------------------------ features
@case("ml", "FEATURE_NAMES has twelve unique names")
def _(d):
    from anime_mind.learned import FEATURE_NAMES
    need(len(FEATURE_NAMES) == 12, str(len(FEATURE_NAMES)))
    need(len(set(FEATURE_NAMES)) == 12, "duplicate feature names")
    return ",".join(FEATURE_NAMES[:3]) + ",..."


@case("ml", "extract_features returns a finite 12-vector")
def _(d):
    from anime_mind.learned import extract_features
    f = extract_features(_gradient())
    need(f.shape == (12,), str(f.shape))
    need(np.all(np.isfinite(f)), "non-finite feature")
    return f"shape {f.shape}"


@case("ml", "extract_features uint8 and unit-float inputs agree")
def _(d):
    from anime_mind.learned import extract_features
    img = _gradient()
    a = extract_features(img)
    b = extract_features(img.astype(np.float64) / 255.0)
    need(np.allclose(a, b, atol=1e-9), "float input differs")
    return "identical"


@case("ml", "extract_features accepts 2D and HxWx1 grayscale forms")
def _(d):
    from anime_mind.learned import extract_features
    g = cv2.cvtColor(_gradient(), cv2.COLOR_RGB2GRAY)
    a = extract_features(g)
    b = extract_features(g[:, :, None])
    need(np.allclose(a, b), "2D vs HxWx1 differ")
    need(_close(a[0], float(g.mean() / 255.0), 1e-9), "lum_mean wrong")
    return "same"


@case("ml", "extract_features rejects empty images")
def _(d):
    from anime_mind.learned import extract_features
    for bad in (np.zeros((0, 0, 3), np.uint8), np.zeros((0,), np.uint8)):
        try:
            extract_features(bad)
            need(False, "accepted empty image")
        except ValueError:
            pass
    return "ValueError"


@case("ml", "extract_features rejects wrong channel counts and ranks")
def _(d):
    from anime_mind.learned import extract_features
    for bad in (np.zeros((4, 4, 2), np.uint8), np.zeros((4, 4, 4), np.uint8),
                np.zeros((4,), np.uint8)):
        try:
            extract_features(bad)
            need(False, f"accepted shape {bad.shape}")
        except ValueError:
            pass
    return "ValueError"


@case("ml", "extract_features is deterministic")
def _(d):
    from anime_mind.learned import extract_features
    img = _color()
    need(np.array_equal(extract_features(img), extract_features(img.copy())), "differs")
    return "exact"


@case("ml", "constant grey image has zero saturation contrast and edges")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    f = dict(zip(FEATURE_NAMES, extract_features(np.full((16, 16, 3), 128, np.uint8))))
    need(_close(f["sat_mean"], 0.0), str(f["sat_mean"]))
    need(_close(f["contrast"], 0.0), str(f["contrast"]))
    need(_close(f["edge_density"], 0.0), str(f["edge_density"]))
    return "zeros"


@case("ml", "black and white images give lum_mean 0 and 1 with dark/bright fractions")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    blk = dict(zip(FEATURE_NAMES, extract_features(np.zeros((8, 8, 3), np.uint8))))
    wht = dict(zip(FEATURE_NAMES, extract_features(np.full((8, 8, 3), 255, np.uint8))))
    need(_close(blk["lum_mean"], 0.0) and _close(blk["dark_frac"], 1.0), "black")
    need(_close(wht["lum_mean"], 1.0) and _close(wht["bright_frac"], 1.0), "white")
    return "0 / 1"


@case("ml", "warmth is positive for red and negative for blue")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    red = np.zeros((8, 8, 3), np.uint8); red[:, :, 0] = 220
    blue = np.zeros((8, 8, 3), np.uint8); blue[:, :, 2] = 220
    wr = dict(zip(FEATURE_NAMES, extract_features(red)))["warmth"]
    wb = dict(zip(FEATURE_NAMES, extract_features(blue)))["warmth"]
    need(wr > 0.5 and wb < -0.5, f"{wr} {wb}")
    return f"red {wr:.2f}, blue {wb:.2f}"


@case("ml", "checkerboard has more edges and sharpness than a flat image")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    flat = dict(zip(FEATURE_NAMES, extract_features(np.full((32, 32, 3), 120, np.uint8))))
    chk = dict(zip(FEATURE_NAMES, extract_features(_checker(32, 32))))
    need(chk["edge_density"] > flat["edge_density"] + 0.05, "edge_density")
    need(chk["sharpness"] > flat["sharpness"] + 0.05, "sharpness")
    return f"edges {chk['edge_density']:.2f} vs {flat['edge_density']:.2f}"


@case("ml", "bright image has higher lum_mean and contrast than a dark one")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    g = _gradient()
    dark = dict(zip(FEATURE_NAMES, extract_features((g * 0.2).astype(np.uint8))))
    bright = dict(zip(FEATURE_NAMES, extract_features((g * 0.2 + 180).clip(0, 255).astype(np.uint8))))
    need(bright["lum_mean"] > dark["lum_mean"] + 0.3, "lum_mean")
    return f"{dark['lum_mean']:.2f} -> {bright['lum_mean']:.2f}"


@case("ml", "entropy is higher for noise than for a constant image")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    rng = np.random.default_rng(5)
    noise = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    e_n = dict(zip(FEATURE_NAMES, extract_features(noise)))["entropy"]
    e_c = dict(zip(FEATURE_NAMES, extract_features(np.full((32, 32, 3), 90, np.uint8))))["entropy"]
    need(e_n > e_c + 0.2, f"{e_n} vs {e_c}")
    return f"{e_c:.2f} -> {e_n:.2f}"


@case("ml", "colorfulness is higher for colour than for grey")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    colour = dict(zip(FEATURE_NAMES, extract_features(_color())))["colorfulness"]
    grey_img = cv2.cvtColor(_color(), cv2.COLOR_RGB2GRAY)
    grey = dict(zip(FEATURE_NAMES, extract_features(grey_img)))["colorfulness"]
    need(colour > grey + 0.02, f"{colour} vs {grey}")
    return f"colour {colour:.3f}, grey {grey:.3f}"


# --------------------------------------------------------------- standardizer
@case("ml", "Standardizer centres and scales training features")
def _(d):
    from anime_mind.learned import Standardizer
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    Z = Standardizer().fit_transform(X)
    need(np.allclose(Z.mean(0), 0.0, atol=1e-12), "mean not zero")
    need(np.allclose(Z.std(0), 1.0, atol=1e-12), "std not one")
    return "mean 0 std 1"


@case("ml", "Standardizer keeps a constant feature finite")
def _(d):
    from anime_mind.learned import Standardizer
    s = Standardizer().fit(np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]]))
    need(_close(s.scale_[0], 1.0), str(s.scale_[0]))
    need(np.allclose(s.transform(np.array([[5.0, 2.0]])), [[0.0, 0.0]]), "not zero")
    return "safe"


@case("ml", "Standardizer inverse_transform round-trips values")
def _(d):
    from anime_mind.learned import Standardizer
    X = np.array([[0.1, 3.0], [0.5, 7.0], [0.9, 11.0]])
    s = Standardizer().fit(X)
    need(np.allclose(s.inverse_transform(s.transform(X)), X), "roundtrip")
    return "exact"


@case("ml", "Standardizer rejects unfitted use and wrong widths")
def _(d):
    from anime_mind.learned import Standardizer
    s = Standardizer()
    for call in (lambda: s.transform(np.zeros((2, 2))), lambda: s.inverse_transform(np.zeros((2, 2)))):
        try:
            call(); need(False, "accepted unfitted")
        except ValueError:
            pass
    s.fit(np.zeros((3, 4)))
    try:
        s.transform(np.zeros((2, 5))); need(False, "accepted width 5")
    except ValueError:
        pass
    return "ValueError"


@case("ml", "Standardizer dict round-trips")
def _(d):
    from anime_mind.learned import Standardizer
    s = Standardizer().fit(np.array([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]]))
    t = Standardizer.from_dict(s.to_dict())
    need(np.allclose(t.transform([[2.0, 4.0]]), s.transform([[2.0, 4.0]])), "diff")
    return "ok"


@case("ml", "Standardizer rejects invalid stored values")
def _(d):
    from anime_mind.learned import Standardizer
    for bad in ({"mean": [0.0], "scale": [0.0]}, {"mean": [0.0, 1.0], "scale": [1.0]},
                {"mean": [float("nan")], "scale": [1.0]}):
        try:
            Standardizer.from_dict(bad); need(False, f"accepted {bad}")
        except (ValueError, KeyError):
            pass
    return "rejected"


# ---------------------------------------------------------------------- ridge
@case("ml", "Ridge fits an exact one-feature linear function")
def _(d):
    from anime_mind.learned import RidgeRegressor
    X = np.linspace(-2, 2, 20).reshape(-1, 1)
    y = 3.0 * X[:, 0] + 1.5
    m = RidgeRegressor(alpha=0.0).fit(X, y)
    need(_close(m.coef_[0], 3.0, 1e-9) and _close(m.intercept_, 1.5, 1e-9), "coef")
    need(np.allclose(m.predict(X), y, atol=1e-9), "pred")
    return "exact"


@case("ml", "Ridge fits multi-feature linear data with R2 above 0.999")
def _(d):
    from anime_mind.learned import RidgeRegressor
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 3.0]) + 0.7
    m = RidgeRegressor(alpha=0.0).fit(X, y)
    need(m.score(X, y) > 0.999, str(m.score(X, y)))
    return f"R2 {m.score(X, y):.6f}"


@case("ml", "Ridge alpha shrinks coefficient magnitude")
def _(d):
    from anime_mind.learned import RidgeRegressor
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 3))
    y = X @ np.array([2.0, -1.0, 0.5])
    small = RidgeRegressor(alpha=0.01).fit(X, y)
    big = RidgeRegressor(alpha=100.0).fit(X, y)
    need(np.linalg.norm(big.coef_) < np.linalg.norm(small.coef_), "did not shrink")
    return f"{np.linalg.norm(small.coef_):.3f} -> {np.linalg.norm(big.coef_):.3f}"


@case("ml", "Ridge rejects negative alpha")
def _(d):
    from anime_mind.learned import RidgeRegressor
    try:
        RidgeRegressor(alpha=-0.1); need(False, "accepted")
    except ValueError:
        pass
    return "ValueError"


@case("ml", "Ridge rejects unfitted predict and wrong feature width")
def _(d):
    from anime_mind.learned import RidgeRegressor
    m = RidgeRegressor()
    try:
        m.predict(np.zeros((1, 2))); need(False, "unfitted")
    except ValueError:
        pass
    m.fit(np.zeros((3, 2)), np.zeros(3))
    try:
        m.predict(np.zeros((1, 3))); need(False, "wrong width")
    except ValueError:
        pass
    return "ValueError"


@case("ml", "Ridge feature_importance is non-negative and sums to one")
def _(d):
    from anime_mind.learned import RidgeRegressor
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 4))
    m = RidgeRegressor().fit(X, X @ np.array([3.0, 0.0, -1.0, 0.5]))
    imp = m.feature_importance()
    need(np.all(imp >= 0) and _close(imp.sum(), 1.0), str(imp))
    need(imp[0] > imp[1], "largest weight not important")
    return f"top {int(np.argmax(imp))}"


@case("ml", "Ridge dict round-trip preserves predictions")
def _(d):
    from anime_mind.learned import RidgeRegressor
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 3))
    m = RidgeRegressor().fit(X, rng.normal(size=30))
    t = RidgeRegressor.from_dict(m.to_dict())
    need(np.allclose(t.predict(X), m.predict(X)), "diff")
    return "ok"


@case("ml", "Ridge rejects malformed stored dicts")
def _(d):
    from anime_mind.learned import RidgeRegressor
    for bad in ({"coef": [], "intercept": 0.0}, {"coef": [1.0, float("inf")], "intercept": 0.0},
                {"coef": [[1.0]], "intercept": 0.0}):
        try:
            RidgeRegressor.from_dict(bad); need(False, f"accepted {bad}")
        except (ValueError, KeyError, TypeError):
            pass
    return "rejected"


@case("ml", "Ridge scores constant targets cleanly")
def _(d):
    from anime_mind.learned import RidgeRegressor
    X = np.arange(10).reshape(-1, 1).astype(float)
    m = RidgeRegressor().fit(X, np.full(10, 0.5))
    need(_close(m.score(X, np.full(10, 0.5)), 1.0), "perfect constant")
    need(_close(m.predict(X)[0], 0.5, 1e-9), "prediction")
    return "score 1.0"


# ------------------------------------------------------------------- logistic
@case("ml", "Logistic separates linearly separable data")
def _(d):
    from anime_mind.learned import LogisticRegression
    rng = np.random.default_rng(6)
    X = np.vstack([rng.normal(-2, 0.3, (30, 2)), rng.normal(2, 0.3, (30, 2))])
    y = np.array([0] * 30 + [1] * 30)
    m = LogisticRegression(lr=0.5, l2=0.0, epochs=300).fit(X, y)
    need(m.accuracy(X, y) == 1.0, str(m.accuracy(X, y)))
    need(m.log_loss(X, y) < 0.1, str(m.log_loss(X, y)))
    return f"acc 1.0 logloss {m.log_loss(X, y):.4f}"


@case("ml", "Logistic predict_proba has two valid columns per row")
def _(d):
    from anime_mind.learned import LogisticRegression
    rng = np.random.default_rng(7)
    X = rng.normal(size=(20, 2))
    y = (X[:, 0] > 0).astype(int)
    m = LogisticRegression(epochs=100).fit(X, y)
    p = m.predict_proba(X)
    need(p.shape == (20, 2), str(p.shape))
    need(np.all((p >= 0) & (p <= 1)), "out of range")
    need(np.allclose(p.sum(1), 1.0), "rows do not sum to 1")
    return "shape (20, 2)"


@case("ml", "Logistic predict returns 0/1 integers")
def _(d):
    from anime_mind.learned import LogisticRegression
    X = np.array([[-1.0], [1.0], [-2.0], [2.0]])
    y = np.array([0, 1, 0, 1])
    m = LogisticRegression(epochs=200).fit(X, y)
    pred = m.predict(X)
    need(set(pred.tolist()) <= {0, 1}, str(pred))
    need(pred.tolist() == y.tolist(), str(pred))
    return str(pred.tolist())


@case("ml", "Logistic rejects labels other than 0/1")
def _(d):
    from anime_mind.learned import LogisticRegression
    try:
        LogisticRegression().fit(np.zeros((4, 2)), np.array([0, 1, 2, 0]))
        need(False, "accepted label 2")
    except ValueError:
        pass
    return "ValueError"


@case("ml", "Logistic rejects invalid hyperparameters")
def _(d):
    from anime_mind.learned import LogisticRegression
    for kwargs in ({"lr": 0.0}, {"l2": -1.0}, {"epochs": 0}):
        try:
            LogisticRegression(**kwargs); need(False, f"accepted {kwargs}")
        except ValueError:
            pass
    return "ValueError"


@case("ml", "Logistic training is deterministic")
def _(d):
    from anime_mind.learned import LogisticRegression
    rng = np.random.default_rng(8)
    X = rng.normal(size=(30, 3))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    a = LogisticRegression(epochs=80).fit(X, y)
    b = LogisticRegression(epochs=80).fit(X, y)
    need(np.allclose(a.coef_, b.coef_) and _close(a.intercept_, b.intercept_, 1e-12), "differs")
    return "exact"


@case("ml", "Logistic larger L2 shrinks the weight norm")
def _(d):
    from anime_mind.learned import LogisticRegression
    rng = np.random.default_rng(9)
    X = rng.normal(size=(60, 4))
    y = (X[:, 0] + rng.normal(0, 0.5, 60) > 0).astype(int)
    a = LogisticRegression(lr=0.1, l2=0.001, epochs=200).fit(X, y)
    b = LogisticRegression(lr=0.1, l2=0.5, epochs=200).fit(X, y)
    need(np.linalg.norm(b.coef_) < np.linalg.norm(a.coef_), "did not shrink")
    return f"{np.linalg.norm(a.coef_):.2f} -> {np.linalg.norm(b.coef_):.2f}"


@case("ml", "Logistic feature_importance sums to one")
def _(d):
    from anime_mind.learned import LogisticRegression
    rng = np.random.default_rng(10)
    X = rng.normal(size=(30, 4))
    y = (X[:, 0] > 0).astype(int)
    imp = LogisticRegression(epochs=100).fit(X, y).feature_importance()
    need(np.all(imp >= 0) and _close(imp.sum(), 1.0), str(imp))
    return "sum 1"


@case("ml", "Logistic dict round-trip preserves predictions")
def _(d):
    from anime_mind.learned import LogisticRegression
    rng = np.random.default_rng(11)
    X = rng.normal(size=(30, 3))
    y = (X[:, 1] > 0).astype(int)
    m = LogisticRegression(epochs=60).fit(X, y)
    t = LogisticRegression.from_dict(m.to_dict())
    need(np.allclose(t.predict_proba(X), m.predict_proba(X)), "diff")
    return "ok"


@case("ml", "Logistic rejects unfitted predict and malformed dicts")
def _(d):
    from anime_mind.learned import LogisticRegression
    m = LogisticRegression()
    try:
        m.predict(np.zeros((1, 2))); need(False, "unfitted")
    except ValueError:
        pass
    for bad in ({"coef": [], "intercept": 0.0}, {"coef": [float("nan")], "intercept": 0.0}):
        try:
            LogisticRegression.from_dict(bad); need(False, f"accepted {bad}")
        except (ValueError, KeyError):
            pass
    return "ValueError"


# --------------------------------------------------------------- degradations
@case("ml", "every degradation at severity 0 returns an exact copy")
def _(d):
    from anime_mind.learned import DEGRADATIONS, degrade_image
    img = _gradient()
    for k in DEGRADATIONS:
        out = degrade_image(img, k, 0.0)
        need(np.array_equal(out, img), k)
        need(out is not img, f"{k} did not copy")
    return f"{len(DEGRADATIONS)} kinds"


@case("ml", "every degradation at severity 1 changes the image")
def _(d):
    from anime_mind.learned import DEGRADATIONS, degrade_image
    img = _gradient()
    for k in DEGRADATIONS:
        out = degrade_image(img, k, 1.0, np.random.default_rng(0))
        need(out.shape == img.shape and out.dtype == np.uint8, k)
        need(not np.array_equal(out, img), f"{k} was a no-op at severity 1")
    return f"{len(DEGRADATIONS)} changed"


@case("ml", "degrade_image rejects an unknown kind even at severity 0")
def _(d):
    from anime_mind.learned import degrade_image
    try:
        degrade_image(_gradient(), "sparkle", 0.0); need(False, "accepted")
    except ValueError:
        pass
    return "ValueError"


@case("ml", "blur lowers sharpness as severity rises")
def _(d):
    from anime_mind.learned import degrade_image, extract_features, FEATURE_NAMES
    idx = FEATURE_NAMES.index("sharpness")
    img = _checker()
    s_lo = extract_features(degrade_image(img, "blur", 0.2))[idx]
    s_hi = extract_features(degrade_image(img, "blur", 0.9))[idx]
    need(s_hi < s_lo, f"{s_lo} -> {s_hi}")
    return f"{s_lo:.3f} -> {s_hi:.3f}"


@case("ml", "noise is deterministic per seed and differs between seeds")
def _(d):
    from anime_mind.learned import degrade_image
    img = _gradient()
    a = degrade_image(img, "noise", 0.5, np.random.default_rng(1))
    b = degrade_image(img, "noise", 0.5, np.random.default_rng(1))
    c = degrade_image(img, "noise", 0.5, np.random.default_rng(2))
    need(np.array_equal(a, b), "same seed differs")
    need(not np.array_equal(a, c), "different seed same")
    return "seeded"


@case("ml", "downscale reduces sharpness on a checkerboard")
def _(d):
    from anime_mind.learned import degrade_image, extract_features, FEATURE_NAMES
    idx = FEATURE_NAMES.index("sharpness")
    img = _checker(64, 64)
    a = extract_features(img)[idx]
    b = extract_features(degrade_image(img, "downscale", 0.9))[idx]
    need(b < a, f"{a} -> {b}")
    return f"{a:.3f} -> {b:.3f}"


@case("ml", "brighten raises and darken lowers lum_mean")
def _(d):
    from anime_mind.learned import degrade_image, extract_features, FEATURE_NAMES
    idx = FEATURE_NAMES.index("lum_mean")
    img = _gradient()
    base = extract_features(img)[idx]
    up = extract_features(degrade_image(img, "brighten", 0.5))[idx]
    down = extract_features(degrade_image(img, "darken", 0.8))[idx]
    need(up > base + 0.05 and down < base - 0.05, f"{base} {up} {down}")
    return f"{down:.2f} < {base:.2f} < {up:.2f}"


@case("ml", "contrast raises the p95-p5 contrast feature")
def _(d):
    from anime_mind.learned import degrade_image, extract_features, FEATURE_NAMES
    idx = FEATURE_NAMES.index("contrast")
    img = (_gradient().astype(np.float64) * 0.15 + 105).astype(np.uint8)
    a = extract_features(img)[idx]
    b = extract_features(degrade_image(img, "contrast", 0.7))[idx]
    need(b > a, f"{a} -> {b}")
    return f"{a:.3f} -> {b:.3f}"


@case("ml", "full saturation turns a colour image grey")
def _(d):
    from anime_mind.learned import degrade_image, extract_features, FEATURE_NAMES
    idx = FEATURE_NAMES.index("sat_mean")
    img = _color()
    a = extract_features(img)[idx]
    b = extract_features(degrade_image(img, "saturation", 1.0))[idx]
    need(a > 0.2 and b < 0.02, f"{a} -> {b}")
    return f"{a:.2f} -> {b:.2f}"


@case("ml", "jpeg degradation changes pixels and is deterministic")
def _(d):
    from anime_mind.learned import degrade_image
    img = _gradient(64, 64)
    a = degrade_image(img, "jpeg", 0.9)
    b = degrade_image(img, "jpeg", 0.9)
    need(np.array_equal(a, b), "non-deterministic")
    need(not np.array_equal(a, img), "no change")
    return "ok"


@case("ml", "fade pushes a dark image toward white")
def _(d):
    from anime_mind.learned import degrade_image, extract_features, FEATURE_NAMES
    idx = FEATURE_NAMES.index("lum_mean")
    img = np.full((16, 16, 3), 20, np.uint8)
    a = extract_features(img)[idx]
    b = extract_features(degrade_image(img, "fade", 0.8))[idx]
    need(b > 0.5 and b > a + 0.4, f"{a} -> {b}")
    return f"{a:.2f} -> {b:.2f}"


@case("ml", "severity is clipped to 0..1")
def _(d):
    from anime_mind.learned import degrade_image
    img = _gradient()
    lo = degrade_image(img, "blur", -2.0)
    hi1 = degrade_image(img, "blur", 2.0)
    hi2 = degrade_image(img, "blur", 1.0)
    need(np.array_equal(lo, img), "negative not clipped")
    need(np.array_equal(hi1, hi2), "above 1 not clipped")
    return "clipped"


@case("ml", "degrade_image accepts 2D grayscale and float input")
def _(d):
    from anime_mind.learned import degrade_image
    g = cv2.cvtColor(_gradient(), cv2.COLOR_RGB2GRAY)
    a = degrade_image(g, "blur", 0.5)
    b = degrade_image(_gradient().astype(np.float64) / 255.0, "blur", 0.5)
    need(a.shape == (32, 48, 3) and a.dtype == np.uint8, "gray shape")
    need(b.shape == (32, 48, 3) and b.dtype == np.uint8, "float shape")
    return "ok"


@case("ml", "composite degradation is deterministic and severity 0 is a no-op")
def _(d):
    from anime_mind.learned import degrade_composite
    img = _gradient()
    need(np.array_equal(degrade_composite(img, 0.0), img), "sev 0 changed")
    r1 = degrade_composite(img, 0.6, rng=np.random.default_rng(4))
    r2 = degrade_composite(img, 0.6, rng=np.random.default_rng(4))
    need(np.array_equal(r1, r2), "non-deterministic")
    need(not np.array_equal(r1, img), "no change")
    return "ok"


@case("ml", "composite degradation reduces quality features monotonically")
def _(d):
    from anime_mind.learned import degrade_composite, extract_features, FEATURE_NAMES
    idx = FEATURE_NAMES.index("sharpness")
    img = _gradient(48, 64)
    a = extract_features(degrade_composite(img, 0.1))[idx]
    b = extract_features(degrade_composite(img, 0.8))[idx]
    need(b < a, f"{a} -> {b}")
    return f"{a:.3f} -> {b:.3f}"


# -------------------------------------------------------------------- dataset
@case("ml", "synthetic_dataset shapes and label threshold match")
def _(d):
    from anime_mind.learned import synthetic_dataset
    X, yq, yl, meta = synthetic_dataset([_gradient(), _checker()], samples_per_image=6, seed=0)
    need(X.shape == (12, 12), str(X.shape))
    need(yq.shape == (12,) and yl.shape == (12,) and len(meta) == 12, "lengths")
    need(np.array_equal(yl, (yq >= 0.5).astype(int)), "label mismatch")
    need(set(yl.tolist()) == {0, 1}, "not both classes")
    return "12x12, balanced"


@case("ml", "synthetic_dataset first sample per image is the untouched key")
def _(d):
    from anime_mind.learned import extract_features, synthetic_dataset
    img = _gradient()
    X, yq, yl, meta = synthetic_dataset([img, _checker()], samples_per_image=4, seed=1)
    need(meta[0]["kind"] == "none" and meta[4]["kind"] == "none", str(meta))
    need(_close(yq[0], 1.0) and yl[0] == 1, "quality not 1")
    need(np.allclose(X[0], extract_features(img)), "feature mismatch")
    return "none@0"


@case("ml", "synthetic_dataset is deterministic per seed")
def _(d):
    from anime_mind.learned import synthetic_dataset
    a = synthetic_dataset([_gradient()], samples_per_image=8, seed=5)
    b = synthetic_dataset([_gradient()], samples_per_image=8, seed=5)
    c = synthetic_dataset([_gradient()], samples_per_image=8, seed=6)
    need(np.array_equal(a[0], b[0]) and a[3] == b[3], "same seed differs")
    need(not np.array_equal(a[0], c[0]), "different seed same")
    return "seeded"


@case("ml", "synthetic_dataset validates sample counts and kinds")
def _(d):
    from anime_mind.learned import synthetic_dataset
    try:
        synthetic_dataset([_gradient()], samples_per_image=0); need(False, "accepted 0 samples")
    except ValueError:
        pass
    try:
        synthetic_dataset([_gradient()], samples_per_image=2, kinds=["nope"]); need(False, "accepted kind")
    except ValueError:
        pass
    return "ValueError"


@case("ml", "synthetic_dataset explicit kinds records single-kind metadata")
def _(d):
    from anime_mind.learned import synthetic_dataset
    X, yq, yl, meta = synthetic_dataset([_gradient()], samples_per_image=8, seed=2, kinds=["blur", "noise"])
    kinds = {m["kind"] for m in meta}
    need(kinds <= {"none", "blur", "noise"} and "none" in kinds, str(kinds))
    need(np.all(np.isfinite(X)), "non-finite")
    return ",".join(sorted(kinds))


@case("ml", "synthetic_dataset features are finite and in plausible bounds")
def _(d):
    from anime_mind.learned import synthetic_dataset
    X, yq, yl, _ = synthetic_dataset([_gradient(), _color(), _checker()], samples_per_image=5, seed=9)
    need(np.all(np.isfinite(X)), "non-finite")
    need(np.all(yq >= 0) and np.all(yq <= 1), "quality range")
    need(X[:, 9].min() >= 0 and X[:, 10].min() >= 0, "fraction negative")
    return f"min {X.min():.3f} max {X.max():.3f}"


@case("ml", "composite dataset class balance has both labels")
def _(d):
    from anime_mind.learned import synthetic_dataset
    X, yq, yl, meta = synthetic_dataset([_gradient()], samples_per_image=20, seed=11)
    need(0 < yl.sum() < len(yl), f"{yl.sum()}/{len(yl)}")
    return f"{int(yl.sum())}/{len(yl)} pass"


# ---------------------------------------------------------------- critic model
@case("ml", "CriticModel.fit returns self with finite metrics")
def _(d):
    m = _train_small()
    need(isinstance(m, __import__("anime_mind.learned", fromlist=["CriticModel"]).CriticModel), "type")
    for k in ("ridge_r2", "ridge_mae", "clf_accuracy", "clf_logloss", "train_r2", "train_accuracy"):
        need(k in m.metrics and np.isfinite(m.metrics[k]), k)
    return f"R2 {m.metrics['ridge_r2']:.3f}, acc {m.metrics['clf_accuracy']:.3f}"


@case("ml", "CriticModel reaches ridge R2 at least 0.8 on synthetic images")
def _(d):
    m = _train_small()
    need(m.metrics["ridge_r2"] >= 0.8, str(m.metrics))
    return f"R2 {m.metrics['ridge_r2']:.3f}"


@case("ml", "CriticModel reaches classifier accuracy at least 0.85")
def _(d):
    m = _train_small()
    need(m.metrics["clf_accuracy"] >= 0.85, str(m.metrics))
    return f"acc {m.metrics['clf_accuracy']:.3f}"


@case("ml", "CriticModel.predict_image returns bounded quality and probability")
def _(d):
    m = _train_small()
    r = m.predict_image(_color())
    need(0.0 <= r["quality"] <= 1.0, str(r))
    need(0.0 <= r["pass_prob"] <= 1.0, str(r))
    need(isinstance(r["pass"], bool), "pass not bool")
    need(r["pass"] == (r["pass_prob"] >= 0.5), "pass threshold")
    return f"q {r['quality']:.3f}, p {r['pass_prob']:.3f}"


@case("ml", "CriticModel.predict_features 1D and 2D inputs agree")
def _(d):
    from anime_mind.learned import extract_features
    m = _train_small()
    f = extract_features(_gradient())
    a = m.predict_features(f)
    b = m.predict_features(f[None, :])
    need(_close(a["quality"], b["quality"], 1e-12), "1D vs 2D")
    return "consistent"


@case("ml", "CriticModel scores the original above a heavily degraded copy")
def _(d):
    from anime_mind.learned import degrade_composite
    m = _train_small()
    img = _gradient()
    good = m.predict_image(img)["quality"]
    bad = m.predict_image(degrade_composite(img, 0.85))["quality"]
    need(good > bad + 0.15, f"{good} vs {bad}")
    return f"{good:.3f} > {bad:.3f}"


@case("ml", "CriticModel pass probability drops after heavy degradation")
def _(d):
    from anime_mind.learned import degrade_composite
    m = _train_small()
    img = _checker()
    good = m.predict_image(img)["pass_prob"]
    bad = m.predict_image(degrade_composite(img, 0.9))["pass_prob"]
    need(good >= bad, f"{good} < {bad}")
    return f"{good:.3f} >= {bad:.3f}"


@case("ml", "CriticModel JSON round-trip preserves predictions")
def _(d):
    m = _train_small()
    path = os.path.join(d, "critic.json")
    m.save(path)
    t = type(m).load(path)
    for img in (_gradient(), _checker(), _color()):
        a = m.predict_image(img)
        b = t.predict_image(img)
        need(_close(a["quality"], b["quality"], 1e-9) and _close(a["pass_prob"], b["pass_prob"], 1e-9), "diff")
    return "exact"


@case("ml", "CriticModel.save is atomic and leaves valid JSON")
def _(d):
    m = _train_small()
    path = os.path.join(d, "nested", "critic.json")
    m.save(path)
    need(not os.path.exists(path + ".tmp"), "tmp left behind")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    need(data["format"] == "anime-mind-critic" and data["version"] == 1, "schema")
    return "valid"


@case("ml", "CriticModel.load missing and corrupt files fail clearly")
def _(d):
    from anime_mind.learned import CriticModel
    try:
        CriticModel.load(os.path.join(d, "missing.json")); need(False, "missing accepted")
    except FileNotFoundError:
        pass
    bad = os.path.join(d, "bad.json")
    with open(bad, "w", encoding="utf-8") as f:
        f.write("{not json")
    try:
        CriticModel.load(bad); need(False, "corrupt accepted")
    except ValueError:
        pass
    return "FileNotFoundError / ValueError"


@case("ml", "CriticModel.from_dict rejects wrong format version and features")
def _(d):
    from anime_mind.learned import CriticModel
    base = _train_small().to_dict()
    for key, val in (("format", "other"), ("version", 99), ("feature_names", ["x"])):
        bad = dict(base)
        bad[key] = val
        try:
            CriticModel.from_dict(bad); need(False, f"accepted {key}={val}")
        except ValueError:
            pass
    bad = dict(base)
    bad["ridge"] = dict(base["ridge"], coef=[1.0])
    try:
        CriticModel.from_dict(bad); need(False, "accepted short weights")
    except (ValueError, KeyError):
        pass
    return "rejected"


@case("ml", "CriticModel.fit validates images and test_frac")
def _(d):
    from anime_mind.learned import CriticModel
    try:
        CriticModel().fit([]); need(False, "accepted zero images")
    except ValueError:
        pass
    for tf in (0.0, 1.0, -0.1, 1.5):
        try:
            CriticModel(test_frac=tf); need(False, f"accepted test_frac {tf}")
        except ValueError:
            pass
    return "ValueError"


@case("ml", "CriticModel.report lists format features metrics and importance")
def _(d):
    from anime_mind.learned import FEATURE_NAMES
    r = _train_small().report()
    need(r["format"] == "anime-mind-critic" and r["version"] == 1, "header")
    need(r["features"] == list(FEATURE_NAMES), "features")
    need("ridge_r2" in r["metrics"] and "clf_accuracy" in r["metrics"], "metrics")
    need(set(r["ridge_importance"]) == set(FEATURE_NAMES), "importance keys")
    need(_close(sum(r["ridge_importance"].values()), 1.0, 1e-4), "importance sum")
    return "ok"


@case("ml", "CriticModel feature importance has twelve non-negative weights")
def _(d):
    imp = _train_small().feature_importance()
    need(len(imp) == 12 and all(v >= 0 for v in imp.values()), "bad importance")
    need(_close(sum(imp.values()), 1.0, 1e-4), "sum")
    return f"top {max(imp, key=imp.get)}"


@case("ml", "CriticModel training is deterministic for the same seed")
def _(d):
    from anime_mind.learned import CriticModel
    imgs = [_gradient(), _checker()]
    a = CriticModel(samples_per_image=8, seed=4).fit(imgs)
    b = CriticModel(samples_per_image=8, seed=4).fit(imgs)
    need(a.metrics == b.metrics, "metrics differ")
    need(np.allclose(a.ridge.coef_, b.ridge.coef_), "weights differ")
    return "exact"


@case("ml", "CriticModel works with a single image and small sample count")
def _(d):
    from anime_mind.learned import CriticModel
    m = CriticModel(samples_per_image=6, seed=1, test_frac=0.33).fit([_gradient()])
    need(m.metrics["ridge_r2"] >= 0.5, str(m.metrics))
    return f"R2 {m.metrics['ridge_r2']:.3f}"


@case("ml", "CriticModel.to_dict is JSON serialisable")
def _(d):
    dct = _train_small().to_dict()
    text = json.dumps(dct)
    need(len(text) > 100 and '"format": "anime-mind-critic"' in text, "json")
    need(len(dct["ridge"]["coef"]) == 12 and len(dct["logistic"]["coef"]) == 12, "weights")
    return f"{len(text)} bytes"


@case("ml", "CriticModel predict rejects unfitted model")
def _(d):
    from anime_mind.learned import CriticModel
    try:
        CriticModel().predict_image(_gradient()); need(False, "unfitted accepted")
    except ValueError:
        pass
    return "ValueError"


# ------------------------------------------------------------------------ CLI
def _run_cli(*args):
    return subprocess.run([sys.executable, CRITIC_CLI, *args], capture_output=True,
                          text=True, timeout=120)


def _write_pngs(d):
    for i, img in enumerate((_gradient(), _checker(), _color())):
        cv2.imwrite(os.path.join(d, f"img{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


@case("ml", "critic.py --help exits cleanly")
def _(d):
    r = _run_cli("--help")
    need(r.returncode == 0, r.stderr)
    need("train" in r.stdout and "score" in r.stdout, "subcommands missing")
    return "ok"


@case("ml", "critic.py train writes a model and prints report JSON")
def _(d):
    _write_pngs(d)
    out = os.path.join(d, "model.json")
    r = _run_cli("train", "--images", d, "--out", out, "--samples", "8", "--seed", "2")
    need(r.returncode == 0, r.stderr)
    need(os.path.exists(out), "model not written")
    rep = json.loads(r.stdout)
    need(rep["format"] == "anime-mind-critic" and rep["metadata"]["images"] == 3, "report")
    return f"R2 {rep['metrics']['ridge_r2']:.3f}"


@case("ml", "critic.py report prints metrics for a saved model")
def _(d):
    _write_pngs(d)
    out = os.path.join(d, "model.json")
    need(_run_cli("train", "--images", d, "--out", out, "--samples", "6").returncode == 0, "train failed")
    r = _run_cli("report", "--model", out)
    need(r.returncode == 0, r.stderr)
    rep = json.loads(r.stdout)
    need("ridge_r2" in rep["metrics"] and len(rep["ridge_importance"]) == 12, "report")
    return "ok"


@case("ml", "critic.py score returns quality and pass fields")
def _(d):
    _write_pngs(d)
    out = os.path.join(d, "model.json")
    need(_run_cli("train", "--images", d, "--out", out, "--samples", "8").returncode == 0, "train failed")
    r = _run_cli("score", "--model", out, "--image", os.path.join(d, "img0.png"))
    need(r.returncode == 0, r.stderr)
    res = json.loads(r.stdout)
    need(isinstance(res, dict) and 0 <= res["quality"] <= 1 and 0 <= res["pass_prob"] <= 1, str(res))
    need(isinstance(res["pass"], bool), "pass bool")
    return f"q {res['quality']:.3f}"


@case("ml", "critic.py score --features returns twelve features")
def _(d):
    _write_pngs(d)
    out = os.path.join(d, "model.json")
    need(_run_cli("train", "--images", d, "--out", out, "--samples", "6").returncode == 0, "train failed")
    r = _run_cli("score", "--model", out, "--image", os.path.join(d, "img1.png"), "--features")
    need(r.returncode == 0, r.stderr)
    res = json.loads(r.stdout)
    need(len(res["features"]) == 12 and all(isinstance(v, (int, float)) for v in res["features"].values()), "features")
    return "12 features"


@case("ml", "critic.py train with no images exits with code 2")
def _(d):
    out = os.path.join(d, "model.json")
    r = _run_cli("train", "--images", d, "--out", out)
    need(r.returncode == 2, f"rc {r.returncode}")
    need(not os.path.exists(out), "wrote model")
    return "rc 2"


@case("ml", "critic.py score on a missing model exits non-zero")
def _(d):
    r = _run_cli("score", "--model", os.path.join(d, "nope.json"),
                 "--image", os.path.join(d, "nope.png"))
    need(r.returncode != 0, "returned 0")
    return f"rc {r.returncode}"


@case("ml", "critic.py train skips sheet contact-sheet images in a directory")
def _(d):
    _write_pngs(d)
    cv2.imwrite(os.path.join(d, "sheet.png"), cv2.cvtColor(_gradient(), cv2.COLOR_RGB2BGR))
    out = os.path.join(d, "model.json")
    r = _run_cli("train", "--images", d, "--out", out, "--samples", "6")
    need(r.returncode == 0, r.stderr)
    rep = json.loads(r.stdout)
    need(rep["metadata"]["images"] == 3, str(rep["metadata"]))
    return "sheet ignored"


# --------------------------------------------- extra ML cases (20 additional)
@case("ml", "Ridge MAE is zero on an exact linear fit")
def _(d):
    from anime_mind.learned import RidgeRegressor
    X = np.linspace(-1, 1, 15).reshape(-1, 1)
    y = 2.5 * X[:, 0] - 0.4
    m = RidgeRegressor(alpha=0.0).fit(X, y)
    need(_close(m.mae(X, y), 0.0, 1e-9), str(m.mae(X, y)))
    return f"MAE {m.mae(X, y):.2e}"


@case("ml", "Ridge fit rejects mismatched X and y lengths")
def _(d):
    from anime_mind.learned import RidgeRegressor
    try:
        RidgeRegressor().fit(np.zeros((4, 2)), np.zeros(3)); need(False, "accepted")
    except ValueError:
        pass
    return "ValueError"


@case("ml", "Logistic fit rejects mismatched X and y lengths")
def _(d):
    from anime_mind.learned import LogisticRegression
    try:
        LogisticRegression().fit(np.zeros((4, 2)), np.zeros(3)); need(False, "accepted")
    except ValueError:
        pass
    return "ValueError"


@case("ml", "Logistic predict matches the 0.5 probability threshold")
def _(d):
    from anime_mind.learned import LogisticRegression
    rng = np.random.default_rng(12)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] - X[:, 1] > 0).astype(int)
    m = LogisticRegression(epochs=120).fit(X, y)
    need(np.array_equal(m.predict(X), (m.predict_proba(X)[:, 1] >= 0.5).astype(int)), "mismatch")
    return "consistent"


@case("ml", "Standardizer fit_transform equals fit then transform")
def _(d):
    from anime_mind.learned import Standardizer
    X = np.array([[1.0, 4.0], [2.0, 9.0], [4.0, 16.0]])
    a = Standardizer().fit_transform(X)
    s = Standardizer().fit(X)
    need(np.allclose(a, s.transform(X)), "differs")
    return "equal"


@case("ml", "Standardizer to_dict stores finite mean and scale of equal length")
def _(d):
    from anime_mind.learned import Standardizer
    s = Standardizer().fit(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]]))
    dct = s.to_dict()
    need(len(dct["mean"]) == len(dct["scale"]) == 3, "length")
    need(np.all(np.isfinite(dct["mean"])) and np.all(np.isfinite(dct["scale"])), "non-finite")
    return "3 / 3"


@case("ml", "degrade_composite explicit ops matches sequential degrade_image")
def _(d):
    from anime_mind.learned import degrade_composite, degrade_image
    img = _gradient(48, 64)
    ops = ("blur", "downscale")
    a = degrade_composite(img, 0.6, ops)
    b = degrade_image(degrade_image(img, "blur", 0.6), "downscale", 0.6)
    need(np.array_equal(a, b), "differs")
    return "exact"


@case("ml", "degrade_composite rejects an unknown op and clips severity")
def _(d):
    from anime_mind.learned import degrade_composite
    img = _gradient()
    try:
        degrade_composite(img, 0.5, ("nope",)); need(False, "accepted op")
    except ValueError:
        pass
    need(np.array_equal(degrade_composite(img, -1.0), img), "negative not clipped")
    need(np.array_equal(degrade_composite(img, 2.0), degrade_composite(img, 1.0)), "above 1 not clipped")
    return "clipped"


@case("ml", "synthetic_dataset single explicit kind yields only none and that kind")
def _(d):
    from anime_mind.learned import synthetic_dataset
    X, yq, yl, meta = synthetic_dataset([_gradient()], samples_per_image=6, seed=3, kinds=["blur"])
    kinds = {m["kind"] for m in meta}
    need(kinds == {"none", "blur"}, str(kinds))
    need(X.shape == (6, 12) and yl.shape == (6,), "shapes")
    return "none + blur"


@case("ml", "CriticModel default metadata marks the composite training set")
def _(d):
    from anime_mind.learned import CriticModel, COMPOSITE_OPS
    m = CriticModel(samples_per_image=6, seed=1).fit([_gradient(), _color()])
    need(m.metadata["composite"] is True, str(m.metadata))
    need(m.metadata["kinds"] == list(COMPOSITE_OPS), str(m.metadata["kinds"]))
    return "composite"


@case("ml", "CriticModel explicit kinds metadata marks composite False")
def _(d):
    from anime_mind.learned import CriticModel
    m = CriticModel(samples_per_image=8, seed=1, kinds=["blur", "noise"]).fit([_gradient()])
    need(m.metadata["composite"] is False, str(m.metadata))
    need(m.metadata["kinds"] == ["blur", "noise"], str(m.metadata["kinds"]))
    return "explicit"


@case("ml", "CriticModel survives a JSON string round-trip with equal metrics")
def _(d):
    from anime_mind.learned import CriticModel
    m = _train_small()
    t = CriticModel.from_dict(json.loads(json.dumps(m.to_dict())))
    need(t.metrics == m.metrics, "metrics differ")
    a, b = m.predict_image(_gradient()), t.predict_image(_gradient())
    need(_close(a["quality"], b["quality"], 1e-12) and _close(a["pass_prob"], b["pass_prob"], 1e-12), "pred")
    return "exact"


@case("ml", "CriticModel float and uint8 inputs score identically")
def _(d):
    m = _train_small()
    img = _color()
    a = m.predict_image(img)
    b = m.predict_image(img.astype(np.float64) / 255.0)
    need(_close(a["quality"], b["quality"], 1e-9) and _close(a["pass_prob"], b["pass_prob"], 1e-9), "differs")
    return "same"


@case("ml", "CriticModel report train and test counts sum to samples")
def _(d):
    r = _train_small().report()
    md = r["metadata"]
    need(md["train"] + md["test"] == md["samples"], str(md))
    need(md["samples"] == md["images"] * md["samples_per_image"], str(md))
    return f"{md['train']} + {md['test']} = {md['samples']}"


@case("ml", "CriticModel fit rejects a one-class dataset")
def _(d):
    from anime_mind.learned import CriticModel
    try:
        CriticModel(samples_per_image=1, seed=1).fit([_gradient()]); need(False, "accepted")
    except ValueError:
        pass
    return "ValueError"


@case("ml", "load_images returns RGB channel order and rejects unreadable files")
def _(d):
    from anime_mind.learned import load_images
    img = np.zeros((8, 8, 3), np.uint8)
    img[:, :, 0] = 200
    p = os.path.join(d, "red.png")
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    got = load_images([p])[0]
    need(got.dtype == np.uint8 and got.shape == (8, 8, 3), "shape")
    need(int(got[0, 0, 0]) == 200 and int(got[0, 0, 2]) == 0, "channel order")
    try:
        load_images([os.path.join(d, "missing.png")]); need(False, "read missing")
    except ValueError:
        pass
    return "RGB / ValueError"


@case("ml", "critic.py score on several images returns a list of results")
def _(d):
    _write_pngs(d)
    out = os.path.join(d, "model.json")
    need(_run_cli("train", "--images", d, "--out", out, "--samples", "6").returncode == 0, "train failed")
    r = _run_cli("score", "--model", out, "--image",
                 os.path.join(d, "img0.png"), os.path.join(d, "img1.png"))
    need(r.returncode == 0, r.stderr)
    res = json.loads(r.stdout)
    need(isinstance(res, list) and len(res) == 2, str(res)[:200])
    need(all("quality" in x and "pass" in x for x in res), "fields")
    return "2 results"


@case("ml", "critic.py score on a directory scores every image")
def _(d):
    _write_pngs(d)
    out = os.path.join(d, "model.json")
    need(_run_cli("train", "--images", d, "--out", out, "--samples", "6").returncode == 0, "train failed")
    r = _run_cli("score", "--model", out, "--image", d)
    need(r.returncode == 0, r.stderr)
    res = json.loads(r.stdout)
    need(isinstance(res, list) and len(res) == 3, str(len(res)) if isinstance(res, list) else str(res)[:200])
    return "3 results"


@case("ml", "critic.py train is deterministic across two runs")
def _(d):
    from anime_mind.learned import CriticModel
    _write_pngs(d)
    a, b = os.path.join(d, "m1.json"), os.path.join(d, "m2.json")
    args = ("train", "--images", d, "--samples", "6", "--seed", "5",
            "--alpha", "0.5", "--l2", "0.02", "--lr", "0.3", "--epochs", "50")
    need(_run_cli(*args, "--out", a).returncode == 0, "train 1 failed")
    need(_run_cli(*args, "--out", b).returncode == 0, "train 2 failed")
    ma, mb = CriticModel.load(a), CriticModel.load(b)
    need(ma.metrics == mb.metrics, "metrics differ")
    need(np.array_equal(ma.ridge.coef_, mb.ridge.coef_) and _close(ma.ridge.intercept_, mb.ridge.intercept_, 1e-12), "ridge")
    need(np.array_equal(ma.logistic.coef_, mb.logistic.coef_) and _close(ma.logistic.intercept_, mb.logistic.intercept_, 1e-12), "logistic")
    return "identical"


@case("ml", "critic.py train persists custom hyperparameters in the saved model")
def _(d):
    from anime_mind.learned import CriticModel
    _write_pngs(d)
    out = os.path.join(d, "model.json")
    r = _run_cli("train", "--images", d, "--out", out, "--samples", "6", "--seed", "9",
                 "--alpha", "0.5", "--l2", "0.02", "--lr", "0.3", "--epochs", "50")
    need(r.returncode == 0, r.stderr)
    m = CriticModel.load(out)
    need(_close(m.ridge.alpha, 0.5), str(m.ridge.alpha))
    need(_close(m.logistic.l2, 0.02) and _close(m.logistic.lr, 0.3), "logistic")
    need(m.logistic.epochs == 50 and m.metadata["seed"] == 9, "epochs/seed")
    return "alpha 0.5, l2 0.02, lr 0.3, epochs 50, seed 9"


# ------------------------------------------ 20 more ML cases (matrix wave 3)
@case("ml", "extract_features sharpness is non-negative on random noise")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    rng = np.random.default_rng(21)
    noise = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    f = dict(zip(FEATURE_NAMES, extract_features(noise)))
    need(f["sharpness"] >= 0.0 and np.isfinite(f["sharpness"]), str(f["sharpness"]))
    return f"sharpness {f['sharpness']:.3f}"


@case("ml", "extract_features entropy stays within 0 to 1")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    rng = np.random.default_rng(22)
    for img in (np.zeros((16, 16, 3), np.uint8),
                rng.integers(0, 256, (32, 32, 3), dtype=np.uint8), _gradient()):
        e = dict(zip(FEATURE_NAMES, extract_features(img)))["entropy"]
        need(0.0 <= e <= 1.0 + 1e-9, str(e))
    return "0..1"


@case("ml", "extract_features dark and bright fractions are valid and disjoint")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    rng = np.random.default_rng(23)
    img = rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)
    f = dict(zip(FEATURE_NAMES, extract_features(img)))
    need(0.0 <= f["dark_frac"] <= 1.0 and 0.0 <= f["bright_frac"] <= 1.0, "range")
    need(f["dark_frac"] + f["bright_frac"] <= 1.0 + 1e-9, "overlap")
    return f"dark {f['dark_frac']:.2f}, bright {f['bright_frac']:.2f}"


@case("ml", "extract_features saturation mean and std are bounded")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    rng = np.random.default_rng(24)
    img = rng.integers(0, 256, (20, 20, 3), dtype=np.uint8)
    f = dict(zip(FEATURE_NAMES, extract_features(img)))
    need(0.0 <= f["sat_mean"] <= 1.0 + 1e-9 and f["sat_std"] >= 0.0, str(f))
    return f"mean {f['sat_mean']:.2f}"


@case("ml", "extract_features contrast stays between zero and one")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    rng = np.random.default_rng(25)
    for img in (np.zeros((10, 10, 3), np.uint8), _gradient(),
                rng.integers(0, 256, (20, 20, 3), dtype=np.uint8)):
        c = dict(zip(FEATURE_NAMES, extract_features(img)))["contrast"]
        need(0.0 <= c <= 1.0 + 1e-9, str(c))
    return "0..1"


@case("ml", "extract_features warmth equals mean red minus blue")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    img = _color()
    got = dict(zip(FEATURE_NAMES, extract_features(img)))["warmth"]
    a = img.astype(np.float64) / 255.0
    expect = float((a[:, :, 0] - a[:, :, 2]).mean())
    need(_close(got, expect, 1e-9), f"{got} vs {expect}")
    return f"{got:.3f}"


@case("ml", "extract_features zeros image has zero edges and sharpness")
def _(d):
    from anime_mind.learned import extract_features, FEATURE_NAMES
    f = dict(zip(FEATURE_NAMES, extract_features(np.zeros((16, 16, 3), np.uint8))))
    need(_close(f["edge_density"], 0.0) and _close(f["sharpness"], 0.0), str(f))
    need(_close(f["lum_mean"], 0.0), "lum_mean")
    return "zeros"


@case("ml", "darken at severity 1 leaves a near-black image")
def _(d):
    from anime_mind.learned import degrade_image, extract_features, FEATURE_NAMES
    idx = FEATURE_NAMES.index("lum_mean")
    img = _gradient()
    before = extract_features(img)[idx]
    after = extract_features(degrade_image(img, "darken", 1.0))[idx]
    need(after < before * 0.2 and after >= 0.0, f"{before} -> {after}")
    return f"{before:.2f} -> {after:.2f}"


@case("ml", "fade at severity 1 turns a black image white")
def _(d):
    from anime_mind.learned import degrade_image
    out = degrade_image(np.zeros((8, 8, 3), np.uint8), "fade", 1.0)
    need(np.all(out == 255), str(out.min()))
    return "all 255"


@case("ml", "brighten raises lum_mean monotonically with severity")
def _(d):
    from anime_mind.learned import degrade_image, extract_features, FEATURE_NAMES
    idx = FEATURE_NAMES.index("lum_mean")
    img = _gradient()
    lo = extract_features(degrade_image(img, "brighten", 0.2))[idx]
    hi = extract_features(degrade_image(img, "brighten", 0.6))[idx]
    need(hi > lo, f"{lo} -> {hi}")
    return f"{lo:.2f} -> {hi:.2f}"


@case("ml", "noise at severity 1 keeps shape dtype and uint8 range")
def _(d):
    from anime_mind.learned import degrade_image
    img = _gradient(24, 36)
    out = degrade_image(img, "noise", 1.0, np.random.default_rng(3))
    need(out.shape == img.shape and out.dtype == np.uint8, "shape/dtype")
    need(not np.array_equal(out, img), "no change")
    need(int(out.min()) >= 0 and int(out.max()) <= 255, "range")
    return f"range {int(out.min())}..{int(out.max())}"


@case("ml", "downscale on odd dimensions preserves the original shape")
def _(d):
    from anime_mind.learned import degrade_image
    img = _gradient(33, 47)
    out = degrade_image(img, "downscale", 0.7)
    need(out.shape == (33, 47, 3) and out.dtype == np.uint8, str(out.shape))
    return str(out.shape)


@case("ml", "half saturation lowers saturation without greying the image")
def _(d):
    from anime_mind.learned import degrade_image, extract_features, FEATURE_NAMES
    idx = FEATURE_NAMES.index("sat_mean")
    img = _color()
    before = extract_features(img)[idx]
    after = extract_features(degrade_image(img, "saturation", 0.5))[idx]
    need(before > 0.2 and after < before and after > 0.05, f"{before} -> {after}")
    return f"{before:.2f} -> {after:.2f}"


@case("ml", "synthetic_dataset labels equal one minus severity")
def _(d):
    from anime_mind.learned import synthetic_dataset
    X, yq, yl, meta = synthetic_dataset([_gradient()], samples_per_image=10, seed=4)
    for q, m in zip(yq, meta):
        need(_close(q, 1.0 - m["severity"], 1e-6), f"{q} vs {m}")
    return "10 labels match"


@case("ml", "synthetic_dataset metadata kinds and severities are valid")
def _(d):
    from anime_mind.learned import synthetic_dataset, COMPOSITE_OPS
    X, yq, yl, meta = synthetic_dataset([_gradient()], samples_per_image=12, seed=6)
    allowed = set(COMPOSITE_OPS) | {"none", "composite"}
    for m in meta:
        need(m["kind"] in allowed, str(m))
        need(0.0 <= m["severity"] <= 0.95, str(m))
    need(meta[0]["severity"] == 0.0 and meta[0]["kind"] == "none", str(meta[0]))
    return f"{len(meta)} valid"


@case("ml", "CriticModel predict_features rejects the wrong feature width")
def _(d):
    from anime_mind.learned import CriticModel
    m = _train_small()
    try:
        m.predict_features(np.zeros((1, 5))); need(False, "accepted width 5")
    except ValueError:
        pass
    try:
        m.predict_features(np.zeros((1, 13))); need(False, "accepted width 13")
    except ValueError:
        pass
    return "ValueError"


@case("ml", "CriticModel save twice writes identical bytes")
def _(d):
    m = _train_small()
    path = os.path.join(d, "critic.json")
    m.save(path)
    with open(path, "rb") as f:
        first = f.read()
    m.save(path)
    with open(path, "rb") as f:
        second = f.read()
    need(first == second and len(first) > 100, "bytes differ")
    return f"{len(first)} bytes"


@case("ml", "CriticModel feature_importance matches report ridge_importance")
def _(d):
    m = _train_small()
    need(m.feature_importance() == m.report()["ridge_importance"], "differs")
    return "equal"


@case("ml", "critic.py report on a corrupt model exits non-zero")
def _(d):
    bad = os.path.join(d, "bad.json")
    with open(bad, "w", encoding="utf-8") as f:
        f.write("{not valid json")
    r = _run_cli("report", "--model", bad)
    need(r.returncode != 0, "returned 0")
    return f"rc {r.returncode}"


@case("ml", "critic.py score --features returns twelve finite values")
def _(d):
    _write_pngs(d)
    out = os.path.join(d, "model.json")
    need(_run_cli("train", "--images", d, "--out", out, "--samples", "6").returncode == 0, "train failed")
    r = _run_cli("score", "--model", out, "--image", os.path.join(d, "img2.png"), "--features")
    need(r.returncode == 0, r.stderr)
    res = json.loads(r.stdout)
    vals = list(res["features"].values())
    need(len(vals) == 12 and all(np.isfinite(v) for v in vals), str(vals))
    return "12 finite"


# ---------------------------------------------------------------- real-model
def _real_keys():
    missing = [p for p in REAL_KEYS if not os.path.exists(p)]
    if missing:
        raise Skip("missing real keys: " + ", ".join(os.path.basename(p) for p in missing))
    from anime_mind.learned import load_images
    return load_images(REAL_KEYS)


@case("ml", "trained critic model file exists with valid schema and metrics", real=True)
def _(d):
    if not os.path.exists(REAL_MODEL):
        raise Skip("no trained model at " + REAL_MODEL)
    from anime_mind.learned import CriticModel
    m = CriticModel.load(REAL_MODEL)
    rep = m.report()
    need(rep["metrics"]["ridge_r2"] >= 0.8, str(rep["metrics"]))
    need(rep["metrics"]["clf_accuracy"] >= 0.85, str(rep["metrics"]))
    need(rep["metadata"]["composite"] is True, "not composite")
    return f"R2 {rep['metrics']['ridge_r2']:.3f}, acc {rep['metrics']['clf_accuracy']:.3f}"


@case("ml", "trained critic passes all five real keys", real=True)
def _(d):
    if not os.path.exists(REAL_MODEL):
        raise Skip("no trained model")
    from anime_mind.learned import CriticModel
    m = CriticModel.load(REAL_MODEL)
    scores = [m.predict_image(img) for img in _real_keys()]
    need(all(0 <= s["quality"] <= 1 and 0 <= s["pass_prob"] <= 1 for s in scores), "range")
    need(all(s["pass"] for s in scores), str([s["pass_prob"] for s in scores]))
    return f"min q {min(s['quality'] for s in scores):.3f}, min p {min(s['pass_prob'] for s in scores):.3f}"


@case("ml", "trained critic prefers a real key over its degraded copy", real=True)
def _(d):
    if not os.path.exists(REAL_MODEL):
        raise Skip("no trained model")
    from anime_mind.learned import CriticModel, degrade_composite
    m = CriticModel.load(REAL_MODEL)
    keys = _real_keys()
    ok = 0
    for img in keys:
        bad = degrade_composite(img, 0.85)
        if m.predict_image(img)["quality"] > m.predict_image(bad)["quality"] + 0.1:
            ok += 1
    need(ok == len(keys), f"{ok}/{len(keys)} keys preferred")
    return f"{ok}/{len(keys)} preferred"


@case("ml", "trained critic feature importance ranks sharpness and contrast", real=True)
def _(d):
    if not os.path.exists(REAL_MODEL):
        raise Skip("no trained model")
    from anime_mind.learned import CriticModel, FEATURE_NAMES
    m = CriticModel.load(REAL_MODEL)
    imp = m.feature_importance()
    need(set(imp) == set(FEATURE_NAMES), "keys")
    need(_close(sum(imp.values()), 1.0, 1e-3), "sum")
    need(imp["sharpness"] > 0.01 and imp["contrast"] > 0.01, str(imp))
    top = sorted(imp.items(), key=lambda kv: -kv[1])[:3]
    return ", ".join(f"{k} {v:.2f}" for k, v in top)


@case("ml", "fresh critic trained on the real keys reaches R2 0.8", real=True)
def _(d):
    from anime_mind.learned import CriticModel
    keys = _real_keys()
    m = CriticModel(samples_per_image=10, seed=7).fit(keys)
    need(m.metrics["ridge_r2"] >= 0.8, str(m.metrics))
    need(m.metrics["clf_accuracy"] >= 0.8, str(m.metrics))
    return f"R2 {m.metrics['ridge_r2']:.3f}, acc {m.metrics['clf_accuracy']:.3f}"


@case("ml", "critic.py scores a real key with the trained model", real=True)
def _(d):
    if not os.path.exists(REAL_MODEL):
        raise Skip("no trained model")
    key = REAL_KEYS[3]
    if not os.path.exists(key):
        raise Skip("missing " + key)
    r = _run_cli("score", "--model", REAL_MODEL, "--image", key, "--features")
    need(r.returncode == 0, r.stderr)
    res = json.loads(r.stdout)
    need(res["pass"] is True and len(res["features"]) == 12, str(res)[:200])
    return f"rooftop q {res['quality']:.3f} p {res['pass_prob']:.3f}"
