"""Config for the whole pipeline. Change knobs here, nowhere else."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The four species behind ~90% of Indian envenomings.
BIG_FOUR = ("Spectacled Cobra", "Common Krait", "Russell's Viper", "Saw-scaled Viper")

# Elapids -> neurotoxic (paralysis, airway). Vipers -> haemotoxic (bleeding, kidney).
SPECIES_SYNDROME = {
    "Spectacled Cobra": "neurotoxic",
    "Monocled Cobra": "neurotoxic",
    "King Cobra": "neurotoxic",
    "Common Krait": "neurotoxic",
    "Russell's Viper": "haemotoxic",
    "Saw-scaled Viper": "haemotoxic",
    "Common Sand Boa": "none",
    "Green Tree Vine": "none",
    "Banded Racer": "none",
    "Common Trinket": "none",
    "Common Rat Snake": "none",
    "Checkered Keelback": "none",
    "Indian Rock Python": "none",
}

SYNDROME_CAPABILITY = {
    "neurotoxic": ("antivenom", "ventilator"),
    "haemotoxic": ("antivenom", "blood_bank"),
    "uncertain": ("antivenom",),
    "none": (),
}


@dataclass(frozen=True)
class CostMatrix:
    """Missing an envenoming is far worse than an unnecessary referral.

    Only the ratio matters. 50:1 is an assumption, not a measurement - see the
    sensitivity sweep in evaluate.py.
    """
    false_negative: float = 50.0
    false_positive: float = 1.0
    abstain: float = 3.0
    true_positive: float = 0.0
    true_negative: float = 0.0

    @property
    def fn_fp_ratio(self):
        return self.false_negative / self.false_positive


@dataclass(frozen=True)
class Config:
    dataset_dir: Path = Path("/home/claude/snakes")
    artifacts_dir: Path = ROOT / "artifacts"
    reports_dir: Path = ROOT / "reports"
    data_dir: Path = ROOT / "data"

    seed: int = 20260809

    # near-duplicate detection
    hash_size: int = 8
    dup_hamming_threshold: int = 6
    dup_threshold_sweep: tuple = (0, 2, 4, 6, 8, 10, 12)

    image_size: int = 256
    feature_grid: int = 2

    test_frac: float = 0.20
    val_frac: float = 0.15
    cv_folds: int = 5
    cv_repeats: int = 3

    n_bootstrap: int = 2000
    ece_bins: int = 15

    occlusion_patch: int = 96
    occlusion_stride: int = 48

    cost: CostMatrix = field(default_factory=CostMatrix)

    def ensure_dirs(self):
        for d in (self.artifacts_dir, self.reports_dir, self.data_dir):
            d.mkdir(parents=True, exist_ok=True)


CFG = Config()
