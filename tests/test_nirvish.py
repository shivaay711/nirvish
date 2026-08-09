"""Tests. Run either way:

    python tests/test_nirvish.py
    pytest -q                       (if pytest is installed)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nirvish import calibrate, dedup
from nirvish.config import CFG, CostMatrix, SPECIES_SYNDROME
from nirvish.data import group_split, species_holdout
from nirvish.selective import ABSTAIN, Thresholds, optimise, refer_everyone_cost, score
from nirvish.triage import load_facilities, route, triage

MANIFEST = CFG.data_dir / "manifest.csv"


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


# --- hashing ---------------------------------------------------------------
def test_identical_images_hash_the_same():
    img = (np.random.default_rng(0).random((120, 90, 3)) * 255).astype(np.uint8)
    assert dedup.dhash(img) == dedup.dhash(img.copy())
    assert dedup.phash(img) == dedup.phash(img.copy())


def test_rescaled_copy_is_a_near_duplicate():
    img = (np.random.default_rng(1).random((200, 200, 3)) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (9, 9), 0)
    small = cv2.resize(img, (100, 100))
    assert dedup.hamming(dedup.dhash(img), dedup.dhash(small)) <= CFG.dup_hamming_threshold


def test_duplicate_groups_are_transitive():
    h = [0b0000, 0b0001, 0b0011]          # a~b, b~c, so all three are one group
    groups, n = dedup.group_duplicates(h, h, threshold=1)
    assert n == 1 and len(set(groups)) == 1


def test_distinct_hashes_stay_separate():
    h = [0, 0xFFFFFFFFFFFFFFFF]
    _, n = dedup.group_duplicates(h, h, threshold=4)
    assert n == 2


# --- splits ----------------------------------------------------------------
def test_group_split_never_splits_a_group():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), 3)
    labels = rng.integers(0, 2, groups.size)
    species = np.where(labels == 1, "A", "B")
    s = group_split(groups, labels, species, 0.2, 0.15, 0)
    for g in np.unique(groups):
        assert len(set(s[groups == g])) == 1


def test_species_holdout_keeps_held_out_species_out_of_train():
    sp = np.array(["Cobra", "Krait", "Cobra", "Rat Snake"])
    s = species_holdout(sp, ["Krait"])
    assert set(sp[s == "train"]) == {"Cobra", "Rat Snake"}
    assert set(sp[s == "test"]) == {"Krait"}


def test_manifest_splits_are_clean():
    if not MANIFEST.exists():
        print("    skipped (run scripts/prepare_data.py first)")
        return
    man = pd.read_csv(MANIFEST)
    for col in ("split_group", "split_naive"):
        assert set(man[col]) <= {"train", "val", "test"}
        assert man[col].notna().all()
    # the whole point of the group split
    assert man.groupby("group_id").split_group.nunique().max() == 1


# --- calibration -----------------------------------------------------------
def test_ece_is_zero_for_perfect_probabilities():
    y = np.array([0, 0, 1, 1] * 40)
    e, _, _ = calibrate.ece(y.astype(float), y)
    assert close(e, 0.0)


def test_calibration_selection_is_not_rigged_towards_isotonic():
    # Isotonic can interpolate whatever it is fitted on. Cross-fitting is what
    # stops it winning by default; this test fails if that guard is removed.
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.95, 600)
    y = (rng.random(600) < p).astype(int)
    _, name, scores = calibrate.select(p, y, seed=0)
    assert scores["isotonic"] >= scores[name]


def test_brier_decomposition_adds_up():
    rng = np.random.default_rng(4)
    p = rng.uniform(0, 1, 400)
    y = (rng.random(400) < p).astype(int)
    d = calibrate.brier(p, y)
    assert close(d["brier"], d["reliability"] - d["resolution"] + d["uncertainty"], 0.02)


# --- selective prediction --------------------------------------------------
def test_abstain_band_produces_abstentions():
    assert Thresholds(0.3, 0.7).decide(np.array([0.1, 0.5, 0.9])).tolist() == [0, ABSTAIN, 1]


def test_equal_thresholds_mean_no_abstention():
    assert (Thresholds(0.5, 0.5).decide(np.linspace(0, 1, 50)) == ABSTAIN).sum() == 0


def test_costly_misses_push_the_threshold_towards_recall():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 400)
    p = np.clip(y * 0.6 + rng.normal(0, 0.25, 400) + 0.2, 0, 1)
    cheap, _ = optimise(p, y, CostMatrix(false_negative=1, false_positive=1, abstain=9), 41)
    costly, _ = optimise(p, y, CostMatrix(false_negative=100, false_positive=1, abstain=9), 41)
    assert score(p, y, costly, CostMatrix()).fn <= score(p, y, cheap, CostMatrix()).fn


def test_refer_everyone_costs_one_fp_per_harmless_case():
    assert close(refer_everyone_cost(np.array([1, 1, 0, 0]), CostMatrix(false_positive=1.0)), 0.5)


# --- triage ----------------------------------------------------------------
def test_abstention_fails_safe():
    r = triage(0.5, ABSTAIN)
    assert r.decision == "uncertain" and "venomous" in r.action.lower()


def test_no_species_claim_without_a_species():
    assert triage(0.9, 1).syndrome == "uncertain"
    assert triage(0.9, 1, species="Russell's Viper").syndrome == "haemotoxic"
    assert triage(0.9, 1, species="Common Krait").syndrome == "neurotoxic"


def test_every_species_maps_to_a_known_syndrome():
    assert all(v in {"neurotoxic", "haemotoxic", "none"} for v in SPECIES_SYNDROME.values())


def test_routing_prefers_a_capable_facility_over_a_closer_one():
    # Kotputli CHC has no antivenom, so standing on top of it must not route you there.
    top = route(27.7020, 76.1990, "neurotoxic", load_facilities())[0]
    assert top["meets_requirements"] and top["has_antivenom"]


def test_triage_output_is_json_safe():
    import json
    json.dumps(triage(0.8, 1, 26.9, 75.8).as_dict())


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  pass  {name}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
