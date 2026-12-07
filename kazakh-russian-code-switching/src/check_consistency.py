"""Check that the numbers written in the documentation match the result files.

Two checks:
1. Every three-decimal number (for example 0.733 or +0.037) in README.md and docs/*.md must
   equal, after rounding, a value stored in results/*.csv, results/historical/*.csv or
   results/final_metrics.json. Numbers from the partner's sentiment study are allowed only
   from the short list below, with their source.
2. Headline statements (corpus counts, headline scores, derived confusion matrices) must be
   present in the documents that report them.

    python src/check_consistency.py          # exit code 1 if anything does not match
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
# Numbers quoted from the partner's sentiment repository (not produced by this project).
PARTNER_NUMBERS = {
    "0.598": "sentiment holdout macro-F1, word TF-IDF + LR (partner README)",
    "0.634": "sentiment macro-F1 for heuristic NO screen (partner presentation/combined_analysis.json)",
    "0.540": "sentiment macro-F1 for heuristic YES screen (partner presentation/combined_analysis.json)",
    "0.562": "sentiment macro-F1 for heuristic UNCLEAR screen (partner presentation/combined_analysis.json)",
}
NUM_RE = re.compile(r"(?<![\d.])([+\-−]?)(0\.\d{3})(?!\d)")


def reference_values() -> set[str]:
    vals: set[float] = set()
    files = [*(ROOT / "results").glob("*.csv"), *(ROOT / "results" / "historical").glob("*.csv"),
             *(ROOT / "results" / "reproduction").glob("*.csv")]
    for f in files:
        df = pd.read_csv(f)
        for c in df.select_dtypes("number").columns:
            vals.update(df[c].dropna().astype(float).tolist())
    for fm in [*(ROOT / "results").glob("*.json"), *(ROOT / "results" / "reproduction").glob("*.json")]:
        def walk(o):
            if isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
            elif isinstance(o, (int, float)) and not isinstance(o, bool):
                vals.add(float(o))
        walk(json.loads(fm.read_text(encoding="utf-8")))
    out = set()
    for v in vals:
        for x in (v, -v):
            out.add(f"{round(x, 3):.3f}")
    return out


def headline_claims() -> list[tuple[str, str]]:
    """(document, exact text that must appear). Uses the comment-level rerun when it exists."""
    fm = ROOT / "results" / "final_metrics.json"
    if fm.exists():
        m = json.loads(fm.read_text(encoding="utf-8"))["metrics"]
        f = lambda s, p: f"{m[f'{s}|{p}']['macro_f1_fold_mean']:.3f}"  # noqa: E731
        final = m["grouped|csaware_full"]
    else:
        cm = pd.read_csv(ROOT / "results/historical/derived_confusion_matrices.csv")
        ref = cm[(cm.representation == "word+char") & (cm.model == "LR")].set_index(["scheme", "preprocessing"])
        f = lambda s, p: f"{ref.loc[(s, p), 'macro_f1_fold_mean']:.3f}"  # noqa: E731
        final = ref.loc[("grouped", "csaware_full")]
    claims = []
    for doc in ("README.md", "docs/final_report.md"):
        claims += [(doc, "6,118"), (doc, "884"), (doc, "5,234"),
                   (doc, f("stratified", "csaware_full")), (doc, f("grouped", "csaware_full")),
                   (doc, f("stratified", "standard")), (doc, f("grouped", "standard")),
                   (doc, f"{int(final['TP'])}"), (doc, f"{int(final['FP'])}")]
    claims.append(("docs/dataset_card.md", "6,982"))
    claims.append(("docs/dataset_card.md", "7,483"))
    return claims


def main() -> int:
    ref = reference_values()
    problems = []
    for doc in DOCS:
        text = doc.read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), 1):
            for sign, num in NUM_RE.findall(line):
                if num in ref or num in PARTNER_NUMBERS:
                    continue
                problems.append(f"{doc.relative_to(ROOT)}:{line_no}: {sign}{num} not found in result files")
    for doc, needle in headline_claims():
        p = ROOT / doc
        if not p.exists():
            problems.append(f"{doc}: missing document")
        elif needle not in p.read_text(encoding="utf-8"):
            problems.append(f"{doc}: expected headline value {needle!r} not found")
    checked = sum(len(NUM_RE.findall(d.read_text(encoding="utf-8"))) for d in DOCS)
    if problems:
        print("\n".join(problems))
        print(f"\n{len(problems)} problem(s); {checked} numbers checked in {len(DOCS)} documents")
        return 1
    print(f"OK: {checked} three-decimal numbers in {len(DOCS)} documents match the result files; "
          f"{len(headline_claims())} headline values present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
