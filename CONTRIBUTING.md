# Contributing

Small project, simple rules.

1. Branch off `main`: `git checkout -b your-feature`
2. Keep changes additive where you can — new module, new script, new test file.
3. Every new module needs tests. Run both suites before pushing:
   ```
   python tests/test_nirvish.py
   ```
4. Never hand-edit numbers in the README. They come from `reports/metrics.json`
   via `python scripts/update_readme.py`.
5. If your change affects a reported result, re-run `python -m nirvish.evaluate`
   and commit the updated `reports/metrics.json` alongside it.
6. Open a pull request describing what you measured, not just what you built.
   Negative results are welcome — the project reports its own failures on purpose.
