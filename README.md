# NIRVISH

**Snakebite triage that knows when to keep quiet.**

India loses an estimated **58,000 people a year** to snakebite — roughly half the world's
total, more than any other country — and **43% of those deaths happen before the victim
reaches a hospital** ([Nature Communications, 2025](https://www.nature.com/articles/s41467-025-64849-2)).
The WHO classifies snakebite envenoming as a Neglected Tropical Disease. Ninety percent of
bites come from four species.

NIRVISH takes a photograph of the snake and answers three questions:

1. **Is this venomous?** — calibrated probability, not a bare label
2. **Should we answer at all?** — an abstain band chosen by expected harm, not by F1
3. **Where should this person go?** — the nearest facility that can *treat* them, which is
   not the same as the nearest facility

It never diagnoses and never picks a drug. More on why below.

---

## Why abstention is the whole product

A classifier that must answer every time is the wrong instrument when the two errors cost
wildly different amounts. Calling a Russell's viper harmless can kill someone. Calling a rat
snake venomous costs a bus fare and a wasted afternoon. Accuracy, F1 and AUROC all treat
those as interchangeable.

So the operating point is chosen by minimising expected harm under an explicit cost matrix,
the model is allowed to return *"not confident — treat as venomous and get to antivenom"*,
and every result is compared against the policy any triage tool actually has to beat:
**refer everyone**.

## Results

<!-- results:start -->

Model: **ensemble** on 1780 images across 13 species. Test split n=357, 64.4% venomous.

| Metric | Value |
|---|---|
| AUROC (test) | 0.739  (95% CI 0.685–0.792) |
| Average precision | 0.822 |
| F1 (venomous) @0.5 | 0.804 |
| Balanced accuracy @0.5 | 0.643 |
| Cross-validated AUROC | 0.684 ± 0.025 |
| ECE, uncalibrated → calibrated | 0.035 → 0.081 (platt) |
| Brier | 0.192 |
| AURC (lower better) | 0.184 |

**Decision quality** — the number that matters is not accuracy, it is cost per case against the policy of simply referring everyone, at a 50:1 harm ratio.

| Policy | Cost / case | Missed envenomings | Coverage |
|---|---|---|---|
| Refer everyone | 0.356 | 0 | – |
| Model, no abstention | 3.440 | 23 (10.0%) | 100% |
| Model at operating point | 0.476 | 1 (0.4%) | 100.0% |

Verdict: the model **does not beat** refer-everyone at this harm ratio.

**Two checks most projects skip**

- *Duplicate leakage.* The dataset was scraped from Google, so we hashed every image and split by duplicate group. Duplicate rate is only 0.9%, and the leak-free split scores 0.739 against 0.740 for a naive image-level split — a gap of +0.002. We expected leakage to matter here. It doesn't, and we report that rather than dropping the check.
- *Unseen species.* Holding out Common Trinket and Monocled Cobra entirely, AUROC falls to 0.529 (+0.210). India has far more than thirteen snake species, so this is the number that decides whether the system is deployable.

<sub>Generated from `reports/metrics.json` by `scripts/update_readme.py`. Do not edit by hand.</sub>

<!-- results:end -->

## What it does not do

India treats bites from all four medically important species with the **same polyvalent
antivenom**. Knowing the species therefore does not change which vial is given, and any
system implying otherwise would be dangerous. What identification changes is what the
receiving facility must be ready for:

| Syndrome | Species | Facility needs |
|---|---|---|
| Neurotoxic | cobras, kraits | airway support, ventilator |
| Haemotoxic | Russell's viper, saw-scaled viper | coagulation testing, blood bank |

That is a routing decision, not a prescription. NIRVISH is decision support, not a medical
device, and every response says so.

## Method

**Data.** [Indian-Snakes-Dataset](https://github.com/arjun921/Indian-Snakes-Dataset) —
1,780 readable images, 13 species, 65% venomous. Images are not redistributed here;
`scripts/prepare_data.py` clones them from the source. Scraped from Google, so provenance
and label quality are uneven — see Limitations.

**Splitting.** Every image gets a 64-bit dHash and pHash. Images within Hamming distance 6
on either hash are grouped by transitive closure, and splits are dealt at *group* level
stratified jointly on label and species, so no photograph can appear on both sides.

**Features.** No pretrained weights were available in the build environment, so these are
hand-designed: HSV/Lab histograms on a 1×1 + 2×2 pyramid, Local Binary Patterns on grey and
hue, GLCM statistics, a Gabor bank, HOG, and edge statistics — 837 dimensions. This suits
the task better than it might sound; Indian snake ID leans on pattern and texture, which is
what these descriptors were built for. Training data is mirror-augmented; validation and
test are not.

**Model.** Six estimators (logistic regression, RBF-SVM, random forest, extra trees,
histogram gradient boosting, and a soft-voting ensemble of four), selected on validation
AUROC with the full leaderboard written to `reports/model_selection.json`.

**Calibration.** Platt and isotonic are compared by *cross-fitted* ECE on validation, then
refitted. Selecting on the same data a calibrator was fitted to always picks isotonic — it
can interpolate the fit set exactly — and there is a test that fails if that guard is removed.

**Explanation.** Occlusion sensitivity, which measures the model's actual response to
removing information rather than inferring it from gradients. Plus a background test: mask
the snake out and see how much of the score survives. Web-scraped images correlate habitat
with species, so a model can score well by recognising roads and enclosures.

## Run it

```bash
git clone https://github.com/arjun921/Indian-Snakes-Dataset.git   # set dataset_dir in config.py
pip install -r requirements.txt

python scripts/prepare_data.py     # hashes, audit, splits, features  (~9 min)
python tests/test_nirvish.py       # 19 tests
python -m nirvish.train            # fit, calibrate, choose operating point
python -m nirvish.evaluate         # writes reports/metrics.json
python scripts/update_readme.py    # pulls the results table above from that file
python scripts/make_samples.py     # demo images for the web app

python -m uvicorn web.app:app --port 8000
```

No npm, no build step, no CDN. The interface is plain HTML, CSS and JavaScript served from
disk, so it starts with one command and does not care how bad the venue wi-fi is.

## Layout

```
src/nirvish/
  config.py      every knob, plus the species→syndrome table and cost matrix
  dedup.py       dHash/pHash, union-find grouping, leakage audit
  data.py        manifest, group-aware / naive / open-set splits
  features.py    colour, LBP, GLCM, Gabor, HOG, edges
  model.py       the six estimators
  calibrate.py   Platt, isotonic, ECE, Brier decomposition
  selective.py   abstain bands, expected cost, risk–coverage, refer-everyone baseline
  explain.py     occlusion saliency, foreground/background test
  triage.py      syndrome mapping, first aid, facility routing
  train.py       fit → calibrate → pick operating point
  evaluate.py    the only place reported numbers come from
web/             Starlette API + hand-written frontend
tests/           19 tests, including split-integrity and fail-safe checks
```

## Limitations

Read these before quoting any number.

- **The dataset is scraped from Google.** Labels are unverified, provenance is unclear, and
  habitat correlates with species. The background test in `explain.py` exists because of this.
- **No pretrained CNN.** The build environment had no PyPI, HuggingFace or Git-LFS access, so
  a fine-tuned backbone was not an option. A CNN would very likely score higher; the feature
  extractor sits behind one function, so swapping it in is a contained change.
- **Thirteen species.** India has far more. The open-set result is the honest estimate of what
  happens when the model meets something new, and it is not reassuring.
- **The facility ledger is simulated.** Town names and coordinates are real Rajasthan
  locations; antivenom stock, ventilator and blood-bank availability and report times are
  invented for the demo. Live deployment needs a real inventory integration — that is the
  hard part, and it is deliberately isolated in `triage.py`.
- **The 50:1 harm ratio is an assumption**, not a measurement. `cost_sensitivity` in
  `metrics.json` re-derives the operating point from 5:1 to 200:1 so no conclusion rests on it.
- **Not a medical device.** No clinical validation, no regulatory approval, no claim of
  diagnostic accuracy in the field.

## Next

- Fine-tuned CNN backbone behind the existing feature interface, and a fair comparison
- Species-level head, so syndrome is asserted rather than defaulted to "prepare for both"
- Real antivenom stock feed from a state health inventory
- Field images rather than curated web photographs — the domain shift is likely large

## Credits

Dataset: [arjun921/Indian-Snakes-Dataset](https://github.com/arjun921/Indian-Snakes-Dataset).
First aid guidance follows the Indian National Snakebite Management Protocol.
Burden figures from WHO and Nature Communications, cited inline.

Code: MIT.
