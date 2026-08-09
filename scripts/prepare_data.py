"""Build manifest, audit duplicates, make splits, cache features.

    python scripts/prepare_data.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nirvish import dedup, features
from nirvish.config import CFG
from nirvish.data import build_manifest, group_split, naive_split, species_holdout


def main():
    t0 = time.time()
    CFG.ensure_dirs()

    print("[1/5] manifest")
    df = build_manifest(CFG)
    print(f"      {len(df)} images, {df.species.nunique()} species, "
          f"{df.venomous.sum()} venomous / {(1 - df.venomous).sum()} non-venomous")

    print("[2/5] perceptual hashes")
    paths = [Path(p) for p in df.path]
    dh, ph, ok = dedup.compute_hashes(paths, CFG.hash_size)
    df = df.iloc[ok].reset_index(drop=True)
    df["dhash"], df["phash"] = dh, ph

    print("[3/5] duplicate audit")
    reports = dedup.audit(dh, ph, df.species.tolist(), CFG.dup_threshold_sweep)
    for r in reports:
        print(f"      t={r.threshold:>2}  groups={r.n_groups}  dup={r.duplicate_rate:.2%}")
    groups, n_groups = dedup.group_duplicates(dh, ph, CFG.dup_hamming_threshold)
    df["group_id"] = groups

    (CFG.reports_dir / "leakage_audit.json").write_text(json.dumps({
        "n_images": len(df),
        "chosen_threshold": CFG.dup_hamming_threshold,
        "n_groups_at_chosen_threshold": int(n_groups),
        "sweep": [r.as_dict() for r in reports],
    }, indent=2))

    print("[4/5] splits")
    df["split_group"] = group_split(df.group_id.values, df.venomous.values,
                                    df.species.values, CFG.test_frac, CFG.val_frac, CFG.seed)
    df["split_naive"] = naive_split(df.venomous.values, df.species.values,
                                    CFG.test_frac, CFG.val_frac, CFG.seed)
    df["split_openset"] = species_holdout(df.species.values,
                                          ["Monocled Cobra", "Common Trinket"])
    for col in ("split_group", "split_naive"):
        print(f"      {col}: {df[col].value_counts().to_dict()}")

    print("[5/5] features (originals + horizontal flips)")
    paths = [Path(p) for p in df.path]
    X, names, blocks, ok = features.extract_batch(paths, CFG, flip=False)
    df = df.iloc[np.where(ok)[0]].reset_index(drop=True)
    Xf, _, _, okf = features.extract_batch([Path(p) for p in df.path], CFG, flip=True)

    np.savez_compressed(
        CFG.artifacts_dir / "features.npz",
        X=X, X_flip=Xf,
        feature_names=np.array(names, dtype=object),
        block_names=np.array(list(blocks), dtype=object),
        block_bounds=np.array([blocks[b] for b in blocks], np.int64),
    )
    df.to_csv(CFG.data_dir / "manifest.csv", index=False)
    print(f"\ndone in {time.time() - t0:.0f}s   X={X.shape}")


if __name__ == "__main__":
    raise SystemExit(main())
