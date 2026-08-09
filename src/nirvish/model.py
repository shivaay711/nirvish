"""Model zoo. Small and diverse rather than one architecture."""
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_models(seed):
    """class_weight='balanced' throughout - the data is 65% venomous and the
    two error types cost very different amounts."""
    svm = Pipeline([
        ("sc", StandardScaler()),
        ("pca", PCA(n_components=120, random_state=seed)),
        ("clf", SVC(C=8, gamma="scale", probability=True,
                    class_weight="balanced", random_state=seed)),
    ])
    logreg = Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=0.05, max_iter=4000,
                                   class_weight="balanced", random_state=seed)),
    ])
    rf = RandomForestClassifier(800, min_samples_leaf=1, max_features="sqrt",
                                class_weight="balanced_subsample", n_jobs=-1,
                                random_state=seed)
    et = ExtraTreesClassifier(800, min_samples_leaf=1, max_features="sqrt",
                              class_weight="balanced", n_jobs=-1, random_state=seed)
    hgb = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05,
                                         l2_regularization=1.0, early_stopping=True,
                                         random_state=seed)
    ens = VotingClassifier([("svm", svm), ("rf", rf), ("et", et), ("hgb", hgb)],
                           voting="soft")
    return {"logreg": logreg, "svm_rbf": svm, "random_forest": rf,
            "extra_trees": et, "hist_gb": hgb, "ensemble": ens}


def proba(model, X):
    """P(venomous)."""
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)
        return p[:, 1] if p.ndim == 2 else p.ravel()
    return 1 / (1 + np.exp(-model.decision_function(X)))


@dataclass
class Fitted:
    name: str
    estimator: object
    calibrator: object = None
    thresholds: tuple = (0.5, 0.5)
    feature_names: list = None

    def raw_proba(self, X):
        return proba(self.estimator, X)

    def proba(self, X):
        p = self.raw_proba(X)
        return self.calibrator.transform(p) if self.calibrator is not None else p
