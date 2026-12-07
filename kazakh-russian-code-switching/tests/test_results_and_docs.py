import re

import historical_analysis as ha
from conftest import PROJECT, SRC


def test_confusion_matrices_recovered_exactly_from_stored_results():
    overall, by_group = ha.load(PROJECT / "results")
    cm, grp = ha.derive_confusion(overall, by_group)   # raises if any count is not an integer
    assert len(cm) == 48
    assert ((cm.TP + cm.FN) == 884).all() and ((cm.FP + cm.TN) == 5234).all()
    ref = cm.set_index(["scheme", "preprocessing", "representation", "model"])
    assert tuple(ref.loc[("grouped", "csaware_full", "word+char", "LR"), ["TP", "FN", "FP", "TN"]]) == (551, 333, 676, 4558)


def test_documented_numbers_match_result_files():
    import check_consistency
    assert check_consistency.main() == 0


def test_integration_patch_carries_current_source():
    """integration/sentiment_repo.patch must embed the current adapter and detector code."""
    patch = (PROJECT / "integration" / "sentiment_repo.patch").read_text(encoding="utf-8")
    for name in ("cs_detector.py", "sentiment_adapter.py"):
        block = re.search(rf"\+\+\+ b/partner/src/{name}\n@@[^\n]*\n(.*?)(?=\ndiff --git|\Z)", patch, re.S).group(1)
        added = "\n".join(line[1:] for line in block.splitlines())
        assert added.strip() == (SRC / name).read_text(encoding="utf-8").strip(), name


def test_no_private_material_in_public_results():
    for path in (PROJECT / "results").rglob("*.csv"):
        text = path.read_text(encoding="utf-8")
        assert "comment_text" not in text, path
        assert not re.search(r"\bUg[\w-]{20,}AaABAg\b", text), path    # YouTube comment IDs
