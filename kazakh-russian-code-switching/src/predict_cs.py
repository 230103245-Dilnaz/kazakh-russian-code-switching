"""Predict whether a comment contains Kazakh-Russian code-switching.

Examples (run from the project folder):

    python src/predict_cs.py "Керемет видео, спасибо большое!"
    python src/predict_cs.py "Рахмет" "Очень красиво" --explain
    python src/predict_cs.py --file comments.txt --out predictions.csv
    python src/predict_cs.py --file comments.csv --text-column comment_text_clean --out out.csv

Output is one JSON object per comment (or a CSV with --out). The default model is
models/cs_detector.joblib, created by src/final_pipeline.py. Without a model file the
command stops, unless --heuristic is given, in which case the labelled heuristic
pre-annotator is used instead.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sentiment_adapter import _load, detect, resolve_model_path  # noqa: E402


def read_inputs(path: Path, column: str | None) -> list[str]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            return []
        col = column or ("comment_text_clean" if "comment_text_clean" in rows[0] else "text")
        if col not in rows[0]:
            raise SystemExit(f"column {col!r} not found; use --text-column")
        return [r[col] for r in rows]
    return [line.rstrip("\n") for line in path.open(encoding="utf-8") if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("comments", nargs="*", help="comment text(s), quoted in the shell")
    ap.add_argument("--file", type=Path, help="TXT (one comment per line) or CSV input")
    ap.add_argument("--text-column", help="CSV column with the comment text")
    ap.add_argument("--model", help="path to cs_detector.joblib")
    ap.add_argument("--threshold", type=float, default=0.5, help="YES if P(YES) >= threshold (default 0.5)")
    ap.add_argument("--heuristic", action="store_true",
                    help="allow the heuristic pre-annotator when no model file exists")
    ap.add_argument("--explain", action="store_true", help="also print per-token language tags")
    ap.add_argument("--out", type=Path, help="write a CSV instead of JSON lines")
    a = ap.parse_args(argv)

    texts = list(a.comments)
    if a.file:
        texts += read_inputs(a.file, a.text_column)
    if not texts:
        ap.error("give at least one comment or --file")
    if resolve_model_path(a.model) is None and not a.heuristic:
        print("No trained model found (models/cs_detector.joblib).\n"
              "Train it with: python src/final_pipeline.py --data data/private/df_with_density.csv\n"
              "or rerun with --heuristic to use the unvalidated heuristic pre-annotator.", file=sys.stderr)
        return 2

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for t in texts:
        r = detect(t, model_path=a.model, threshold=a.threshold, allow_heuristic=a.heuristic)
        out = {"comment": t, **r}
        if a.explain and r["model_file"]:
            out["explanation"] = _load(str(resolve_model_path(a.model))).explain(t)
        rows.append(out)

    if a.out:
        fields = ["comment", "code_switch", "code_switch_probability", "annotation_confidence",
                  "code_switch_method", "model_file"]
        with a.out.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        print(f"wrote {len(rows)} predictions to {a.out}", file=sys.stderr)
    else:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
