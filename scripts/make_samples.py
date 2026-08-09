"""Copy a few held-out test images into the web app as clickable demo samples.

    python scripts/make_samples.py

Only images from the test split are used, so the demo never shows the model
something it trained on.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nirvish.config import CFG

WANTED = [
    ("Russell's Viper", "Russell's viper (venomous)"),
    ("Common Krait", "Common krait (venomous)"),
    ("Spectacled Cobra", "Spectacled cobra (venomous)"),
    ("Saw-scaled Viper", "Saw-scaled viper (venomous)"),
    ("Common Rat Snake", "Rat snake (harmless)"),
    ("Checkered Keelback", "Checkered keelback (harmless)"),
    ("Indian Rock Python", "Rock python (harmless)"),
]


def main():
    man = pd.read_csv(CFG.data_dir / "manifest.csv")
    test = man[man.split_group == "test"]
    out = Path(__file__).resolve().parents[1] / "web" / "static" / "samples"
    out.mkdir(parents=True, exist_ok=True)

    samples = []
    for species, label in WANTED:
        rows = test[test.species == species]
        if rows.empty:
            print(f"  skip {species} - none in test split")
            continue
        src = Path(rows.iloc[0].path)
        name = species.lower().replace(" ", "_").replace("'", "") + src.suffix.lower()
        shutil.copy(src, out / name)
        samples.append({"file": name, "label": label, "species": species,
                        "venomous": int(rows.iloc[0].venomous)})
        print(f"  {label} -> {name}")

    (out / "samples.json").write_text(json.dumps({
        "note": "Held-out test images. Not seen during training.",
        "samples": samples,
    }, indent=2))
    print(f"\n{len(samples)} samples written to {out}")


if __name__ == "__main__":
    raise SystemExit(main())
