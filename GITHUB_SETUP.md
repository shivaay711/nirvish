# Pushing this to GitHub

The repository is already initialised with history — eleven commits, authored as
`shivaay <sunilcharan2100@gmail.com>`. Change that first if it is wrong.

## 1. Fix the author details (optional)

```bash
git config user.name  "Your Name"
git config user.email "your@email.com"
```

That only affects future commits. To rewrite the existing ones:

```bash
git rebase -r --root --exec 'git commit --amend --no-edit --reset-author'
```

## 2. Create the repo on GitHub

Make an **empty** repository — no README, no .gitignore, no licence, or the first
push will conflict. Name it `nirvish`.

## 3. Push

```bash
git remote add origin https://github.com/<your-username>/nirvish.git
git push -u origin main
```

If you have the GitHub CLI it is one command:

```bash
gh repo create nirvish --public --source=. --remote=origin --push
```

## 4. Set the About section

Description:

> Calibrated snakebite triage with abstention. Chooses when *not* to answer, and
> routes to the nearest facility that actually has antivenom.

Topics: `machine-learning` `computer-vision` `healthcare` `calibration`
`selective-prediction` `scikit-learn` `global-health`

## What is and isn't committed

Committed: all source, tests, docs, the Round 1 deck, and the three JSON reports
under `reports/` — the README table is generated from `reports/metrics.json`, so
those have to be in the repo for it to make sense.

Ignored on purpose (`.gitignore`): `artifacts/` (the trained model and the 8 MB
feature cache), `data/manifest.csv`, the demo sample images, and the dataset
itself. Anyone cloning regenerates all of it:

```bash
pip install -r requirements.txt
git clone https://github.com/arjun921/Indian-Snakes-Dataset.git   # set dataset_dir in config.py
python scripts/prepare_data.py
python -m nirvish.train
python -m nirvish.evaluate
python scripts/make_samples.py
python -m uvicorn web.app:app --port 8000
```

The dataset is deliberately **not** redistributed — it was scraped from Google
Images and the provenance of individual photos is unclear. `prepare_data.py`
fetches it from source instead.

## Before you make it public

- The deck in `docs/` still has `TEAM NAME — replace before submitting` on slide 1.
- Decide whether to declare AI assistance in the README. The hackathon rules
  require declaring it and only penalise overreliance, so declaring costs you
  nothing and looks worse if it comes out later.
