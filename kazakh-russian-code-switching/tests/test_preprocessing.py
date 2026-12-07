from heuristic_annotate import annotate
from preprocessing import CodeSwitchAwarePreprocessor, normalize_and_tokenize, preprocess_standard


def test_standard_removes_placeholders_and_punctuation():
    assert preprocess_standard("Супер видео!!! [URL] [MENTION]") == "супер видео"
    assert preprocess_standard(None) == ""


def test_csaware_normalisation_folds_kazakh_letters_and_fixes_homoglyphs():
    orig, folded = normalize_and_tokenize("Қазақ cара оооочень [URL]")
    assert orig[0] == "қазақ" and folded[0] == "казак"
    assert orig[1] == "сара"                      # Latin "c" repaired inside a Cyrillic word
    assert folded[2] == "оочень"                  # repeated letters squashed to two
    assert folded[3] == "<URL>"


def test_tagger_rule_and_switch_counts():
    p = CodeSwitchAwarePreprocessor().fit(
        ["спасибо очень хорошо", "очень хорошо видео", "рахмет керемет", "керемет рахмет өте"],
        ["RUS", "RUS", "KAZ", "KAZ"])
    f = p.transform_one("өте хорошо")
    assert f["lang_seq"].split()[0] == "K"         # Kazakh-only letter -> K
    assert f["n_tok"] == 2


def test_heuristic_annotator_labels():
    assert annotate("Рахмет, өте жақсы видео екен")["code_switch"] in {"YES", "NO"}
    assert annotate("")["code_switch"] == "UNCLEAR"
    assert annotate("очень хорошо спасибо")["code_switch"] == "NO"
