"""Probability calibration and calibration metrics.

A score of 0.8 should mean wrong one time in five. The abstention logic depends
on that being true, so calibration is not cosmetic here.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


class Platt:
    name = "platt"

    def fit(self, p, y):
        self.lr = LogisticRegression(C=1e6, max_iter=2000).fit(_logit(p).reshape(-1, 1), y)
        return self

    def transform(self, p):
        return self.lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


class Isotonic:
    name = "isotonic"

    def fit(self, p, y):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        return self

    def transform(self, p):
        return np.clip(self.iso.predict(p), 0, 1)


class Identity:
    name = "none"

    def fit(self, p, y):
        return self

    def transform(self, p):
        return np.asarray(p, float)


CALIBRATORS = {"none": Identity, "platt": Platt, "isotonic": Isotonic}


def ece(p, y, n_bins=15):
    """Expected and max calibration error, plus the reliability curve."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    e = m = 0.0
    curve = {"confidence": [], "accuracy": [], "count": [], "bin_lower": []}
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        conf, acc = p[mask].mean(), y[mask].mean()
        gap = abs(acc - conf)
        e += mask.mean() * gap
        m = max(m, gap)
        curve["confidence"].append(float(conf))
        curve["accuracy"].append(float(acc))
        curve["count"].append(int(mask.sum()))
        curve["bin_lower"].append(float(edges[b]))
    return float(e), float(m), curve


def brier(p, y, n_bins=15):
    """Murphy decomposition: brier = reliability - resolution + uncertainty."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    base = y.mean()
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rel = res = 0.0
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        rel += mask.mean() * (p[mask].mean() - y[mask].mean()) ** 2
        res += mask.mean() * (y[mask].mean() - base) ** 2
    return {"brier": float(np.mean((p - y) ** 2)), "reliability": float(rel),
            "resolution": float(res), "uncertainty": float(base * (1 - base))}


def select(p_val, y_val, n_bins=15, seed=0):
    """Pick a calibrator by out-of-fold ECE, then refit on all of val.

    Selecting on the same data the calibrator was fitted to always picks
    isotonic, which can interpolate the fit set exactly. Cross-fitting avoids that.
    """
    y_val = np.asarray(y_val)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    scores = {}
    for name, cls in CALIBRATORS.items():
        oof = np.zeros_like(p_val, dtype=float)
        for tr, te in cv.split(p_val.reshape(-1, 1), y_val):
            oof[te] = cls().fit(p_val[tr], y_val[tr]).transform(p_val[te])
        scores[name] = ece(oof, y_val, n_bins)[0]
    best = min(scores, key=scores.get)
    return CALIBRATORS[best]().fit(p_val, y_val), best, scores
