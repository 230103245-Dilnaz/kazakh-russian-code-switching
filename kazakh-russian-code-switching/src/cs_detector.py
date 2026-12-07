"""Final Kazakh-Russian code-switch detector (YES / NO).

The final configuration is the one reported in the Weeks 7-8 study, fixed before
any new run (no tuning on the evaluation folds):

    preprocessing  : csaware_full
                     (NFKC, placeholders, repeat squashing, homoglyph repair,
                      Kazakh-letter folding + word-level language tags K/R/L/U/N
                      + tag n-grams + numeric switch features)
    representation : TF-IDF word (1-2) + char_wb (2-5)
    classifier     : LogisticRegression(C=10, class_weight="balanced")

Every learned step (language tagger, vectorisers, scaler, classifier) is fitted
on the training comments only. Parameters and feature matrices are identical to
`evaluation.py`; `tests/test_detector.py` checks that the predictions are identical too.

The saved artifact is a plain dict of scikit-learn objects and built-in types,
so it can be loaded from this repository (`python src/predict_cs.py`) or from a
copy of `src/` inside another project (for example `partner/src/` in the shared
sentiment repository) without pickling custom classes.
"""

from __future__ import annotations

import hashlib
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:  # imported as part of a package, e.g. partner.src.cs_detector
    from .preprocessing import CodeSwitchAwarePreprocessor
except ImportError:  # run from src/ or with src/ on sys.path
    from preprocessing import CodeSwitchAwarePreprocessor

FORMAT_VERSION = 1
POSITIVE = "YES"
NEGATIVE = "NO"
CONFIG = {
    "preprocessing": "csaware_full",
    "representation": "word+char",
    "model": "LR",
    "word_tfidf": dict(analyzer="word", ngram_range=(1, 2), lowercase=False, min_df=2,
                       sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"),
    "char_tfidf": dict(analyzer="char_wb", ngram_range=(2, 5), max_features=300_000,
                       lowercase=False, min_df=2, sublinear_tf=True),
    "tag_tfidf": dict(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3),
                      lowercase=False, min_df=2, sublinear_tf=True),
    "classifier": dict(C=10, class_weight="balanced", max_iter=2000),
}
_PREPROCESSOR_PARAMS = ("min_count", "margin", "alpha", "unk_prob")


def _strip_pruned_vocabulary(vec) -> None:
    """Remove `stop_words_` (every n-gram dropped by min_df / max_features).

    scikit-learn keeps these terms only for introspection. In a model trained on
    private comments they would store fragments of single comments, so they are
    deleted before saving; prediction does not use them.
    """
    if hasattr(vec, "stop_words_"):
        delattr(vec, "stop_words_")


class CodeSwitchDetector:
    """Binary code-switch detector with a fold-safe `fit` and portable `save`."""

    def __init__(self, preprocessor_params: dict | None = None):
        self.preprocessor_params = dict(preprocessor_params or {})
        self.metadata: dict = {}

    # ------------------------------------------------------------------ fit
    def fit(self, texts, labels, language_labels):
        """Fit on training comments.

        texts           : comment_text_clean strings
        labels          : "YES" / "NO"
        language_labels : final_language_label of the same TRAINING comments
                          (only KAZ / RUS rows are used to learn the tagger lexicon)
        """
        texts = [t if isinstance(t, str) else "" for t in texts]
        labels = np.asarray(labels, dtype=object)
        if set(labels) - {POSITIVE, NEGATIVE}:
            raise ValueError("labels must be YES or NO")
        self.preprocessor_ = CodeSwitchAwarePreprocessor(**self.preprocessor_params).fit(
            texts, list(language_labels))
        feats = self.preprocessor_.transform(texts)
        # fit_transform (not fit + transform) reproduces evaluation.py bit for bit: the two
        # paths differ in the last floating-point digit, and the C=10 logistic regression is
        # sensitive enough for that to flip a few borderline predictions.
        text, tags = feats["text_csaware"].tolist(), feats["lang_seq"].tolist()
        self.word_vec_ = TfidfVectorizer(**CONFIG["word_tfidf"])
        self.char_vec_ = TfidfVectorizer(**CONFIG["char_tfidf"])
        self.tag_vec_ = TfidfVectorizer(**CONFIG["tag_tfidf"])
        blocks = [self.word_vec_.fit_transform(text), self.char_vec_.fit_transform(text),
                  self.tag_vec_.fit_transform(tags)]
        self.scaler_ = StandardScaler().fit(self._numeric(feats))
        blocks.append(sparse.csr_matrix(self.scaler_.transform(self._numeric(feats))))
        X = sparse.hstack(blocks).tocsr()
        self.clf_ = LogisticRegression(**CONFIG["classifier"]).fit(X, labels)
        for v in (self.word_vec_, self.char_vec_, self.tag_vec_, self.preprocessor_.vec_):
            if v is not None:
                _strip_pruned_vocabulary(v)
        return self

    # ------------------------------------------------------------- features
    @staticmethod
    def _numeric(feats: pd.DataFrame) -> np.ndarray:
        num = feats[CodeSwitchAwarePreprocessor.FEATURE_COLUMNS]
        return np.log1p(num.clip(lower=0))

    def _matrix(self, feats: pd.DataFrame):
        return sparse.hstack([
            self.word_vec_.transform(feats["text_csaware"]),
            self.char_vec_.transform(feats["text_csaware"]),
            self.tag_vec_.transform(feats["lang_seq"]),
            sparse.csr_matrix(self.scaler_.transform(self._numeric(feats))),
        ]).tocsr()

    def features(self, texts) -> pd.DataFrame:
        texts = [t if isinstance(t, str) else "" for t in texts]
        return self.preprocessor_.transform(texts)

    # -------------------------------------------------------------- predict
    def predict_proba_yes(self, texts) -> np.ndarray:
        X = self._matrix(self.features(texts))
        j = list(self.clf_.classes_).index(POSITIVE)
        return self.clf_.predict_proba(X)[:, j]

    def predict(self, texts) -> np.ndarray:
        X = self._matrix(self.features(texts))
        return self.clf_.predict(X)

    def explain(self, text: str) -> dict:
        """Per-token language tags and switch counts for one comment."""
        f = self.features([text]).iloc[0]
        return {
            "tokens": f["text_csaware"].split(),
            "tags": f["lang_seq"].split(),
            "n_switch_KR": int(f["n_switch_KR"]),
            "share_kazakh": round(float(f["p_K"]), 3),
            "share_russian": round(float(f["p_R"]), 3),
        }

    # -------------------------------------------------------- persistence
    def to_state(self) -> dict:
        p = self.preprocessor_
        return {
            "format_version": FORMAT_VERSION,
            "config": CONFIG,
            "preprocessor": {
                "params": {k: getattr(p, k) for k in _PREPROCESSOR_PARAMS},
                "lexicon_": dict(p.lexicon_),
                "nb_": p.nb_,
                "vec_": p.vec_,
            },
            "word_vec": self.word_vec_,
            "char_vec": self.char_vec_,
            "tag_vec": self.tag_vec_,
            "scaler": self.scaler_,
            "clf": self.clf_,
            "metadata": self.metadata,
        }

    @classmethod
    def from_state(cls, state: dict) -> "CodeSwitchDetector":
        if state.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported model format {state.get('format_version')!r}")
        pp = state["preprocessor"]
        det = cls(preprocessor_params=pp["params"])
        p = CodeSwitchAwarePreprocessor(**pp["params"])
        p.lexicon_, p.nb_, p.vec_ = dict(pp["lexicon_"]), pp["nb_"], pp["vec_"]
        det.preprocessor_ = p
        det.word_vec_, det.char_vec_, det.tag_vec_ = state["word_vec"], state["char_vec"], state["tag_vec"]
        det.scaler_, det.clf_ = state["scaler"], state["clf"]
        det.metadata = dict(state.get("metadata", {}))
        return det

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata.setdefault("saved_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.metadata.update({"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                              "numpy": np.__version__})
        joblib.dump(self.to_state(), path, compress=3)
        return path

    @classmethod
    def load(cls, path) -> "CodeSwitchDetector":
        return cls.from_state(joblib.load(path))


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pseudonymous_id(comment_id: str) -> str:
    """Stable 12-character public identifier; the YouTube comment ID is not published."""
    return hashlib.sha256(str(comment_id).encode("utf-8")).hexdigest()[:12]
