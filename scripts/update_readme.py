"""Rewrite the results block in README.md from reports/metrics.json.

    python scripts/update_readme.py

Keeps every published number tied to a file the evaluation script wrote, so the
README cannot drift away from the model.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nirvish.config import CFG

START = "<!-- results:start -->"
END = "<!-- results:end -->"


def pct(x):
    return f"{100 * x:.1f}%"


def build(m):
    d, c, s = m["discrimination"], m["calibration"], m["selective"]
    op, base = s["at_operating_point"], s["no_abstention_baseline"]
    lk, os_ = m["leakage_comparison"], m["open_set"]
    sel = json.loads((CFG.reports_dir / "model_selection.json").read_text())

    lines = [
        START,
        "",
        f"Model: **{m['_meta']['model']}** on {m['_meta']['n_images']} images across "
        f"{m['_meta']['n_species']} species. Test split n={d['n']}, "
        f"{pct(d['positive_rate'])} venomous.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| AUROC (test) | {d['auroc']['point']:.3f}  (95% CI {d['auroc']['lo']:.3f}–{d['auroc']['hi']:.3f}) |",
        f"| Average precision | {d['average_precision']['point']:.3f} |",
        f"| F1 (venomous) @0.5 | {d['at_0.5']['f1_venomous']:.3f} |",
        f"| Balanced accuracy @0.5 | {d['at_0.5']['balanced_accuracy']:.3f} |",
        f"| Cross-validated AUROC | {sel['cv']['mean']:.3f} ± {sel['cv']['std']:.3f} |",
        f"| ECE, uncalibrated → calibrated | {c['uncalibrated']['ece']:.3f} → {c['calibrated']['ece']:.3f} "
        f"({sel['calibrator']['chosen']}) |",
        f"| Brier | {c['calibrated']['brier']:.3f} |",
        f"| AURC (lower better) | {s['aurc']:.3f} |",
        "",
        "**Decision quality** — the number that matters is not accuracy, it is cost per case "
        f"against the policy of simply referring everyone, at a {m['_meta']['fn_fp_ratio']:.0f}:1 harm ratio.",
        "",
        "| Policy | Cost / case | Missed envenomings | Coverage |",
        "|---|---|---|---|",
        f"| Refer everyone | {s['refer_everyone_cost_per_case']:.3f} | 0 | – |",
        f"| Model, no abstention | {base['cost_per_case']:.3f} | {base['fn']} "
        f"({pct(base['missed_envenoming_rate'])}) | 100% |",
        f"| Model at operating point | {op['cost_per_case']:.3f} | {op['fn']} "
        f"({pct(op['missed_envenoming_rate'])}) | {pct(op['coverage'])} |",
        "",
        f"Verdict: the model **{'beats' if s['beats_refer_everyone'] else 'does not beat'}** "
        "refer-everyone at this harm ratio.",
        "",
        "**Two checks most projects skip**",
        "",
        f"- *Duplicate leakage.* The dataset was scraped from Google, so we hashed every image and "
        f"split by duplicate group. Duplicate rate is only "
        f"{pct(lk['audit']['sweep'][3]['duplicate_rate'])}, and the leak-free split scores "
        f"{lk['group_split']['auroc']:.3f} against {lk['naive_split']['auroc']:.3f} for a naive "
        f"image-level split — a gap of {lk['auroc_inflation_from_leakage']:+.3f}. We expected "
        f"leakage to matter here. It doesn't, and we report that rather than dropping the check.",
        f"- *Unseen species.* Holding out {' and '.join(os_['held_out_species'])} entirely, AUROC "
        f"falls to {os_['auroc']:.3f} ({os_['auroc_drop_vs_closed_set']:+.3f}). India has far more "
        f"than thirteen snake species, so this is the number that decides whether the system is "
        f"deployable.",
        "",
        f"<sub>Generated from `reports/metrics.json` by `scripts/update_readme.py`. "
        f"Do not edit by hand.</sub>",
        "",
        END,
    ]
    return "\n".join(lines)


def main():
    metrics_path = CFG.reports_dir / "metrics.json"
    if not metrics_path.exists():
        print("no metrics.json - run python -m nirvish.evaluate first")
        return 1

    readme = Path(__file__).resolve().parents[1] / "README.md"
    text = readme.read_text()
    block = build(json.loads(metrics_path.read_text()))

    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        readme.write_text(head + block + tail)
    else:
        readme.write_text(text.rstrip() + "\n\n" + block + "\n")
    print("README results block updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
