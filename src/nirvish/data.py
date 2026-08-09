"""Manifest building and splitting."""
import numpy as np
import pandas as pd

from .config import CFG, SPECIES_SYNDROME

EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}


def build_manifest(cfg=CFG):
    """Walk <root>/<Venomous|Non-Venomous>/<Species>/<images>."""
    rows = []
    for vdir in sorted(p for p in cfg.dataset_dir.iterdir() if p.is_dir()):
        if vdir.name not in ("Venomous", "Non-Venomous"):
            continue
        for sdir in sorted(p for p in vdir.iterdir() if p.is_dir()):
            for f in sorted(sdir.iterdir()):
                if f.suffix.lower() in EXTS:
                    rows.append({
                        "path": str(f),
                        "species": sdir.name,
                        "venomous": int(vdir.name == "Venomous"),
                        "syndrome": SPECIES_SYNDROME.get(sdir.name, "unknown"),
                    })
    df = pd.DataFrame(rows)
    df["image_id"] = np.arange(len(df))
    return df


def _deal(items, test_frac, val_frac, rng):
    """Split a shuffled list into (test, val, train) index sets."""
    rng.shuffle(items)
    n = len(items)
    n_test = int(round(n * test_frac))
    n_val = int(round((n - n_test) * val_frac))
    if n >= 3:
        n_test = max(1, min(n_test, n - 2))
        n_val = max(1, min(n_val, n - n_test - 1))
    return set(items[:n_test]), set(items[n_test:n_test + n_val])


def group_split(groups, labels, species, test_frac, val_frac, seed):
    """Split by duplicate group so no photo appears on both sides."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(groups), dtype=object)

    # each group takes the stratum of its majority member
    stratum = {}
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        keys = [f"{labels[i]}|{species[i]}" for i in idx]
        vals, counts = np.unique(keys, return_counts=True)
        stratum[g] = vals[counts.argmax()]

    buckets = {}
    for g, s in stratum.items():
        buckets.setdefault(s, []).append(g)

    for gs in buckets.values():
        test_g, val_g = _deal(np.array(gs), test_frac, val_frac, rng)
        for g in gs:
            out[groups == g] = "test" if g in test_g else "val" if g in val_g else "train"
    return out


def naive_split(labels, species, test_frac, val_frac, seed):
    """Ordinary image-level split. Kept so we can measure what leakage costs."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(labels), dtype=object)
    keys = np.array([f"{labels[i]}|{species[i]}" for i in range(len(labels))])
    for key in np.unique(keys):
        idx = np.where(keys == key)[0]
        test_i, val_i = _deal(idx.copy(), test_frac, val_frac, rng)
        for i in idx:
            out[i] = "test" if i in test_i else "val" if i in val_i else "train"
    return out


def species_holdout(species, held_out):
    """Open-set test: whole species never seen in training."""
    return np.where(np.isin(species, list(held_out)), "test", "train")
