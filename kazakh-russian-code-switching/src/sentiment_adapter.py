"""Code-switch detection for the shared sentiment project.

The sentiment repository (kaldybekoff/kk-ru-code-switching-classification-) currently calls

    from partner.src.heuristic_annotate import annotate
    annotate(text)["code_switch"], annotate(text)["annotation_confidence"]

This module offers the same call with the trained detector:

    from partner.src.sentiment_adapter import annotate      # drop-in replacement
    from partner.src.sentiment_adapter import detect        # richer output

`annotate` returns the keys the sentiment code already reads ("code_switch",
"annotation_confidence") plus "code_switch_probability" and "code_switch_method".
If no trained model file is found it falls back to the heuristic pre-annotator and
says so in "code_switch_method", so the two sources are never confused.

Model search order: the `model_path` argument, the CS_DETECTOR_MODEL environment
variable, then models/cs_detector.joblib next to this src/ folder.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

try:
    from .cs_detector import CodeSwitchDetector
    from .heuristic_annotate import annotate as heuristic_annotate
except ImportError:
    from cs_detector import CodeSwitchDetector
    from heuristic_annotate import annotate as heuristic_annotate

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "cs_detector.joblib"
METHOD_MODEL = "trained detector (csaware_full + TF-IDF word+char + logistic regression)"
METHOD_HEURISTIC = "heuristic pre-annotation (no trained model file found; not validated labels)"


def resolve_model_path(model_path=None) -> Path | None:
    for cand in (model_path, os.environ.get("CS_DETECTOR_MODEL"), DEFAULT_MODEL):
        if cand and Path(cand).exists():
            return Path(cand)
    return None


@lru_cache(maxsize=4)
def _load(path: str) -> CodeSwitchDetector:
    return CodeSwitchDetector.load(path)


def confidence_band(p_yes: float) -> str:
    """Map the YES probability to the HIGH / MEDIUM / LOW scale used by the annotation schema."""
    margin = abs(p_yes - 0.5)
    return "HIGH" if margin >= 0.35 else "MEDIUM" if margin >= 0.15 else "LOW"


def detect(text: str, model_path=None, threshold: float = 0.5, allow_heuristic: bool = True) -> dict:
    path = resolve_model_path(model_path)
    if path is None:
        if not allow_heuristic:
            raise FileNotFoundError("No trained model: run src/final_pipeline.py or set CS_DETECTOR_MODEL")
        h = heuristic_annotate(text)
        return {"code_switch": h["code_switch"], "annotation_confidence": h["annotation_confidence"],
                "code_switch_probability": None, "code_switch_method": METHOD_HEURISTIC, "model_file": None}
    det = _load(str(path))
    if not isinstance(text, str) or not text.strip():
        return {"code_switch": "UNCLEAR", "annotation_confidence": "LOW", "code_switch_probability": None,
                "code_switch_method": METHOD_MODEL, "model_file": path.name}
    p = float(det.predict_proba_yes([text])[0])
    return {"code_switch": "YES" if p >= threshold else "NO",
            "annotation_confidence": confidence_band(p),
            "code_switch_probability": round(p, 4),
            "code_switch_method": METHOD_MODEL,
            "model_file": path.name}


def annotate(text: str) -> dict:
    """Drop-in replacement for heuristic_annotate.annotate in the sentiment project."""
    return detect(text)
