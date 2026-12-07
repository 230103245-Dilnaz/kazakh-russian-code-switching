import importlib
import shutil
import sys

import joblib
import numpy as np

import evaluation as ev
from conftest import SRC
from cs_detector import CodeSwitchDetector


def test_detector_matches_evaluation_protocol(synthetic_csv):
    """The final detector must equal evaluation.py's csaware_full + word+char + LR configuration."""
    df = ev.load_dataset(synthetic_csv)
    df["fold"] = ev.make_folds(df, "grouped")
    train, test = df[df.fold != 0], df[df.fold == 0]
    texts = ev.prepare_texts("csaware_full", train, test)
    Xtr, Xte = ev.build_matrices("csaware_full", "word+char", texts["train"], texts["test"])
    ref = ev.make_model("LR").fit(Xtr, train.y).predict(Xte)
    det = CodeSwitchDetector().fit(train.comment_text_clean.tolist(), train.y.to_numpy(),
                                   train.final_language_label.tolist())
    assert (det.predict(test.comment_text_clean.tolist()) == ref).all()


def test_save_load_roundtrip_and_privacy(trained_model):
    det = CodeSwitchDetector.load(trained_model)
    texts = ["Рахмет, очень красиво", "спасибо большое", "керемет екен"]
    p1 = det.predict_proba_yes(texts)
    det2 = CodeSwitchDetector.from_state(det.to_state())
    assert np.allclose(p1, det2.predict_proba_yes(texts))
    state = joblib.load(trained_model)
    for key in ("word_vec", "char_vec", "tag_vec"):
        assert not hasattr(state[key], "stop_words_"), "pruned n-grams must not be stored"
    # only scikit-learn / numpy / built-in objects are pickled, never project classes
    def modules(obj, seen=None):
        if isinstance(obj, dict):
            for v in obj.values():
                yield from modules(v)
        elif obj is not None and not isinstance(obj, (str, int, float, bool, list, tuple)):
            yield type(obj).__module__
    assert all(m.split(".")[0] in {"sklearn", "numpy", "builtins"} for m in modules(state))


def test_adapter_works_from_partner_package_path(tmp_path, trained_model, monkeypatch):
    """Simulate the sentiment repository layout: partner/src/*.py imported as a package."""
    pkg = tmp_path / "partner" / "src"
    pkg.mkdir(parents=True)
    for name in ("preprocessing.py", "heuristic_annotate.py", "cs_detector.py", "sentiment_adapter.py"):
        shutil.copy(SRC / name, pkg / name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("CS_DETECTOR_MODEL", str(trained_model))
    for mod in [m for m in sys.modules if m.startswith("partner")]:
        del sys.modules[mod]
    adapter = importlib.import_module("partner.src.sentiment_adapter")
    out = adapter.annotate("Рахмет, очень красиво получилось")
    assert out["code_switch"] in {"YES", "NO"}
    assert out["annotation_confidence"] in {"HIGH", "MEDIUM", "LOW"}
    assert 0 <= out["code_switch_probability"] <= 1
    assert out["code_switch_method"].startswith("trained detector")


def test_adapter_heuristic_fallback_is_labelled(monkeypatch, tmp_path):
    import sentiment_adapter as sa
    monkeypatch.delenv("CS_DETECTOR_MODEL", raising=False)
    monkeypatch.setattr(sa, "DEFAULT_MODEL", tmp_path / "missing.joblib")
    out = sa.detect("очень хорошо спасибо")
    assert out["code_switch_method"].startswith("heuristic")
    assert out["code_switch_probability"] is None
