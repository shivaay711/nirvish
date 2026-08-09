"""Selective prediction: letting the model refuse to answer.

Accuracy is the wrong objective when one error kills and the other wastes a bus
fare. We pick the operating point by expected cost, allow an abstain band, and
always compare against the trivial policy of referring everyone.
"""
from dataclasses import dataclass, asdict

import numpy as np

from .config import CostMatrix

NONVENOMOUS, VENOMOUS, ABSTAIN = 0, 1, -1


@dataclass
class Thresholds:
    low: float
    high: float

    def decide(self, p):
        p = np.asarray(p, float)
        d = np.full(p.shape, ABSTAIN, int)
        d[p < self.low] = NONVENOMOUS
        d[p >= self.high] = VENOMOUS
        return d

    def as_dict(self):
        return {"low": float(self.low), "high": float(self.high)}


@dataclass
class Outcome:
    coverage: float
    accuracy_on_covered: float
    abstain_rate: float
    tp: int
    fp: int
    tn: int
    fn: int
    abstain_venomous: int
    abstain_nonvenomous: int
    cost_per_case: float
    missed_envenoming_rate: float

    def as_dict(self):
        return asdict(self)


def score(p, y, thr, cost):
    y = np.asarray(y, int)
    d = thr.decide(p)
    tp = int(((d == VENOMOUS) & (y == 1)).sum())
    fp = int(((d == VENOMOUS) & (y == 0)).sum())
    tn = int(((d == NONVENOMOUS) & (y == 0)).sum())
    fn = int(((d == NONVENOMOUS) & (y == 1)).sum())
    av = int(((d == ABSTAIN) & (y == 1)).sum())
    an = int(((d == ABSTAIN) & (y == 0)).sum())

    n = len(y)
    covered = tp + fp + tn + fn
    total = (cost.false_negative * fn + cost.false_positive * fp
             + cost.abstain * (av + an))
    n_ven = int((y == 1).sum())
    return Outcome(
        coverage=covered / n if n else 0.0,
        accuracy_on_covered=(tp + tn) / covered if covered else 0.0,
        abstain_rate=(av + an) / n if n else 0.0,
        tp=tp, fp=fp, tn=tn, fn=fn,
        abstain_venomous=av, abstain_nonvenomous=an,
        cost_per_case=total / n if n else 0.0,
        missed_envenoming_rate=fn / n_ven if n_ven else 0.0,
    )


def optimise(p, y, cost, grid=101):
    """Grid search the (low, high) pair with lowest expected cost.

    low == high means no abstention, so the plain classifier is inside the
    search space and wins if abstaining never pays.
    """
    vals = np.linspace(0, 1, grid)
    best, best_cost = Thresholds(0.5, 0.5), float("inf")
    for lo in vals:
        for hi in vals[vals >= lo]:
            t = Thresholds(float(lo), float(hi))
            c = score(p, y, t, cost).cost_per_case
            if c < best_cost:
                best, best_cost = t, c
    return best, best_cost


def refer_everyone_cost(y, cost):
    """The policy the model has to beat: send every bite to hospital."""
    y = np.asarray(y, int)
    return cost.false_positive * (y == 0).mean()


def risk_coverage(p, y, n=101):
    """Answer only above a confidence level; record error rate among answered."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y).astype(float)
    cov, risk, lvl = [], [], []
    for t in np.linspace(0.5, 1.0, n):
        m = conf >= t
        lvl.append(float(t))
        cov.append(float(m.mean()))
        risk.append(float(1 - correct[m].mean()) if m.any() else 0.0)
    return {"level": lvl, "coverage": cov, "risk": risk}


def aurc(curve):
    """Area under the risk-coverage curve. Lower is better."""
    c = np.asarray(curve["coverage"])
    r = np.asarray(curve["risk"])
    o = np.argsort(c)
    c, r = c[o], r[o]
    return float(np.trapezoid(r, c) / max(c.max() - c.min(), 1e-9))


def cost_sweep(p_val, y_val, p_test, y_test, ratios=(5, 10, 20, 50, 100, 200)):
    """Re-derive the operating point across FN:FP assumptions."""
    out = []
    for r in ratios:
        cost = CostMatrix(false_negative=float(r), false_positive=1.0,
                          abstain=max(1.0, r / 16))
        thr, _ = optimise(p_val, y_val, cost, grid=51)
        o = score(p_test, y_test, thr, cost)
        out.append({
            "fn_fp_ratio": float(r),
            "thresholds": thr.as_dict(),
            "coverage": o.coverage,
            "abstain_rate": o.abstain_rate,
            "missed_envenoming_rate": o.missed_envenoming_rate,
            "fn": o.fn,
            "cost_per_case": o.cost_per_case,
            "refer_everyone_cost": refer_everyone_cost(y_test, cost),
            "beats_refer_everyone": bool(o.cost_per_case < refer_everyone_cost(y_test, cost)),
        })
    return out
