"""Writes reports/metrics.json. Every number we quote comes from here.

    python -m nirvish.evaluate
"""
import json
import time

import joblib
import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from . import calibrate
from .config import CFG
from .model import build_models, proba
from .selective import (Thresholds, aurc, cost_sweep, optimise,
                        refer_everyone_cost, risk_coverage, score)
from .train import load, split


def boot(fn, y, p, n, seed):
    """Percentile bootstrap CI."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        s = rng.integers(0, len(y), len(y))
        if len(np.unique(y[s])) > 1:
            vals.append(fn(y[s], p[s]))
    point = float(fn(y, p))
    if not vals:                            # every resample drew a single class
        return {"point": point, "lo": point, "hi": point}
    a = np.array(vals)
    return {"point": point,
            "lo": float(np.percentile(a, 2.5)),
            "hi": float(np.percentile(a, 97.5))}


def refit(man, X, Xf, col, name, cfg):
    """Train/calibrate/test on a given split column, for the comparisons."""
    Xtr0, ytr0 = split(man, X, col, "train")
    Xtrf0, _ = split(man, Xf, col, "train")
    Xva, yva = split(man, X, col, "val")
    Xte, yte = split(man, X, col, "test")
    if len(yva) == 0:                       # open-set split has no val partition - carve one out
        Xtr0, Xva, Xtrf0, _, ytr0, yva = train_test_split(
            Xtr0, Xtrf0, ytr0, test_size=0.2, stratify=ytr0, random_state=cfg.seed)
    Xtr, ytr = np.vstack([Xtr0, Xtrf0]), np.concatenate([ytr0, ytr0])

    est = build_models(cfg.seed)[name].fit(Xtr, ytr)
    p_te = proba(est, Xte)
    cal, _, _ = calibrate.select(proba(est, Xva), yva, cfg.ece_bins, cfg.seed)
    return {
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "auroc": float(roc_auc_score(yte, p_te)),
        "average_precision": float(average_precision_score(yte, p_te)),
        "ece": calibrate.ece(cal.transform(p_te), yte, cfg.ece_bins)[0],
    }


def main():
    cfg = CFG
    cfg.ensure_dirs()
    t0 = time.time()

    man, X, Xf, _ = load(cfg)
    fm = joblib.load(cfg.artifacts_dir / "model.joblib")
    print(f"evaluating {fm.name}")

    Xva, yva = split(man, X, "split_group", "val")
    Xte, yte = split(man, X, "split_group", "test")
    man_te = man[man.split_group == "test"]

    p_raw, p = fm.raw_proba(Xte), fm.proba(Xte)
    p_va = fm.proba(Xva)
    yhat = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, yhat, labels=[0, 1]).ravel()

    ece_raw, mce_raw, curve_raw = calibrate.ece(p_raw, yte, cfg.ece_bins)
    ece_cal, mce_cal, curve_cal = calibrate.ece(p, yte, cfg.ece_bins)

    rc = risk_coverage(p, yte)
    thr = Thresholds(*fm.thresholds)
    at_op = score(p, yte, thr, cfg.cost)
    no_abstain = score(p, yte, Thresholds(.5, .5), cfg.cost)
    refer_all = refer_everyone_cost(yte, cfg.cost)

    m = {
        "_meta": {
            "generated_by": "python -m nirvish.evaluate",
            "model": fm.name,
            "seed": cfg.seed,
            "n_images": int(len(man)),
            "n_species": int(man.species.nunique()),
            "split": "group-aware (duplicate groups kept intact)",
            "fn_fp_ratio": cfg.cost.fn_fp_ratio,
        },
        "discrimination": {
            "n": int(len(yte)),
            "positive_rate": float(yte.mean()),
            "auroc": boot(roc_auc_score, yte, p, cfg.n_bootstrap, cfg.seed),
            "average_precision": boot(average_precision_score, yte, p, cfg.n_bootstrap, cfg.seed + 1),
            "at_0.5": {
                "accuracy": float((yhat == yte).mean()),
                "balanced_accuracy": float(balanced_accuracy_score(yte, yhat)),
                "f1_venomous": float(f1_score(yte, yhat, zero_division=0)),
                "precision": float(precision_score(yte, yhat, zero_division=0)),
                "recall": float(recall_score(yte, yhat, zero_division=0)),
                "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            },
        },
        "calibration": {
            "uncalibrated": {"ece": ece_raw, "mce": mce_raw, **calibrate.brier(p_raw, yte)},
            "calibrated": {"ece": ece_cal, "mce": mce_cal, **calibrate.brier(p, yte)},
            "reliability_curve_calibrated": curve_cal,
            "reliability_curve_uncalibrated": curve_raw,
        },
        "selective": {
            "operating_point": thr.as_dict(),
            "at_operating_point": at_op.as_dict(),
            "no_abstention_baseline": no_abstain.as_dict(),
            "refer_everyone_cost_per_case": float(refer_all),
            "beats_refer_everyone": bool(at_op.cost_per_case < refer_all),
            "risk_coverage_curve": rc,
            "aurc": aurc(rc),
        },
        "cost_sensitivity": cost_sweep(p_va, yva, p, yte),
        "leakage_comparison": {
            "audit": json.loads((cfg.reports_dir / "leakage_audit.json").read_text()),
            "group_split": refit(man, X, Xf, "split_group", fm.name, cfg),
            "naive_split": refit(man, X, Xf, "split_naive", fm.name, cfg),
        },
        "open_set": refit(man, X, Xf, "split_openset", fm.name, cfg),
    }
    m["leakage_comparison"]["auroc_inflation_from_leakage"] = (
        m["leakage_comparison"]["naive_split"]["auroc"]
        - m["leakage_comparison"]["group_split"]["auroc"])
    m["open_set"]["held_out_species"] = sorted(
        man[man.split_openset == "test"].species.unique().tolist())
    m["open_set"]["auroc_drop_vs_closed_set"] = (
        m["discrimination"]["auroc"]["point"] - m["open_set"]["auroc"])

    rows = []
    d_te = thr.decide(p)
    tmp = man_te.assign(_p=p, _yhat=yhat, _d=d_te)
    for sp, g in tmp.groupby("species"):
        rows.append({"species": sp, "venomous": int(g.venomous.iloc[0]),
                     "n_test": int(len(g)),
                     "mean_predicted_venomous_prob": float(g._p.mean()),
                     "accuracy_at_0.5": float((g._yhat == g.venomous).mean()),
                     "abstain_rate": float((g._d == -1).mean())})
    m["per_species"] = sorted(rows, key=lambda r: (-r["venomous"], r["species"]))
    m["_meta"]["seconds"] = round(time.time() - t0, 1)

    (cfg.reports_dir / "metrics.json").write_text(json.dumps(m, indent=2))

    a = m["discrimination"]["auroc"]
    print(f"\nAUROC        {a['point']:.4f}  [{a['lo']:.4f}, {a['hi']:.4f}]")
    print(f"F1 venomous  {m['discrimination']['at_0.5']['f1_venomous']:.4f}")
    print(f"ECE          {ece_raw:.4f} -> {ece_cal:.4f}")
    print(f"AURC         {m['selective']['aurc']:.4f}")
    print(f"coverage     {at_op.coverage:.3f}   missed envenoming {at_op.missed_envenoming_rate:.4f}")
    print(f"cost/case    {at_op.cost_per_case:.3f}  vs refer-everyone {refer_all:.3f} "
          f"({'beats it' if at_op.cost_per_case < refer_all else 'no better'})")
    print(f"leakage      naive - group AUROC = "
          f"{m['leakage_comparison']['auroc_inflation_from_leakage']:+.4f}")
    print(f"open set     {m['open_set']['auroc']:.4f} "
          f"(drop {m['open_set']['auroc_drop_vs_closed_set']:+.4f})")
    print("\nwrote reports/metrics.json")


if __name__ == "__main__":
    raise SystemExit(main())
