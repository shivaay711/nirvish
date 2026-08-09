"""Fit, calibrate, pick an operating point.

    python -m nirvish.train
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from . import calibrate
from .config import CFG
from .model import Fitted, build_models, proba
from .selective import optimise, refer_everyone_cost, score


def load(cfg=CFG):
    man = pd.read_csv(cfg.data_dir / "manifest.csv")
    blob = np.load(cfg.artifacts_dir / "features.npz", allow_pickle=True)
    X, Xf = blob["X"], blob["X_flip"]
    if len(man) != len(X) or len(man) != len(Xf):
        raise RuntimeError("manifest and features disagree - rerun prepare_data.py")
    return man, X, Xf, list(blob["feature_names"])


def split(man, X, col, value):
    m = (man[col] == value).values
    return X[m], man.loc[m, "venomous"].values.astype(int)


def main():
    cfg = CFG
    cfg.ensure_dirs()
    t0 = time.time()

    man, X, Xf, names = load(cfg)
    Xtr0, ytr0 = split(man, X, "split_group", "train")   # originals, for honest CV
    Xtr_f, _ = split(man, Xf, "split_group", "train")
    Xva, yva = split(man, X, "split_group", "val")

    # mirror-augment training only; val and test stay untouched
    Xtr = np.vstack([Xtr0, Xtr_f])
    ytr = np.concatenate([ytr0, ytr0])
    print(f"train={len(ytr)} (flip-augmented)  val={len(yva)}  dims={X.shape[1]}")

    board, fitted = {}, {}
    for name, est in build_models(cfg.seed).items():
        t = time.time()
        est.fit(Xtr, ytr)
        p = proba(est, Xva)
        board[name] = {"val_auroc": float(roc_auc_score(yva, p)),
                       "val_ap": float(average_precision_score(yva, p)),
                       "fit_s": round(time.time() - t, 1)}
        fitted[name] = est
        print(f"  {name:<15} AUROC={board[name]['val_auroc']:.4f}  "
              f"AP={board[name]['val_ap']:.4f}  ({board[name]['fit_s']}s)")

    best = max(board, key=lambda k: board[k]["val_auroc"])
    print(f"\nselected {best}  (val AUROC {board[best]['val_auroc']:.4f})")

    # CV on originals only. Running it on the augmented set would put a mirrored
    # copy of an image in a different fold from its original, which leaks.
    cv = RepeatedStratifiedKFold(n_splits=cfg.cv_folds, n_repeats=cfg.cv_repeats,
                                 random_state=cfg.seed)
    cvs = cross_val_score(build_models(cfg.seed)[best], Xtr0, ytr0,
                          cv=cv, scoring="roc_auc", n_jobs=1)
    print(f"CV AUROC {cvs.mean():.4f} +/- {cvs.std():.4f}  (originals only, no flips)")

    p_va = proba(fitted[best], Xva)
    cal, cal_name, cal_scores = calibrate.select(p_va, yva, cfg.ece_bins, cfg.seed)
    print(f"calibrator: {cal_name}  (out-of-fold ECE {cal_scores})")

    p_cal = cal.transform(p_va)
    thr, cost_val = optimise(p_cal, yva, cfg.cost)
    baseline = refer_everyone_cost(yva, cfg.cost)
    print(f"operating point low={thr.low:.2f} high={thr.high:.2f}  "
          f"cost/case {cost_val:.3f} vs refer-everyone {baseline:.3f}")

    joblib.dump(Fitted(best, fitted[best], cal, (thr.low, thr.high), names),
                cfg.artifacts_dir / "model.joblib")

    (cfg.reports_dir / "model_selection.json").write_text(json.dumps({
        "selected": best,
        "leaderboard": board,
        "cv": {"mean": float(cvs.mean()), "std": float(cvs.std()),
               "folds": [float(s) for s in cvs]},
        "calibrator": {"chosen": cal_name, "oof_ece": cal_scores},
        "operating_point": {**thr.as_dict(), "val_cost_per_case": float(cost_val),
                            "refer_everyone_cost_per_case": float(baseline),
                            "beats_refer_everyone": bool(cost_val < baseline)},
        "cost_matrix": {"fn": cfg.cost.false_negative, "fp": cfg.cost.false_positive,
                        "abstain": cfg.cost.abstain},
        "n_train": int(len(ytr)), "n_val": int(len(yva)),
        "seconds": round(time.time() - t0, 1),
    }, indent=2))
    print("wrote reports/model_selection.json")


if __name__ == "__main__":
    raise SystemExit(main())
