import json
import subprocess
import sys

import pandas as pd
import pytest

from conftest import PROJECT, SRC

PY = sys.executable


def run(args, **kw):
    return subprocess.run([PY, *args], capture_output=True, text=True, encoding="utf-8", cwd=PROJECT, **kw)


def test_cli_with_model(trained_model):
    r = run([str(SRC / "predict_cs.py"), "Рахмет, очень красиво", "спасибо", "--model", str(trained_model),
             "--explain"])
    assert r.returncode == 0, r.stderr
    rows = [json.loads(line) for line in r.stdout.splitlines()]
    assert len(rows) == 2 and {row["code_switch"] for row in rows} <= {"YES", "NO"}
    assert "tags" in rows[0]["explanation"]


def test_cli_without_model_refuses_unless_heuristic(tmp_path):
    missing = str(tmp_path / "none.joblib")
    env = {"CS_DETECTOR_MODEL": missing, "PATH": ""}
    r = run([str(SRC / "predict_cs.py"), "спасибо", "--model", missing], env=env)
    if (PROJECT / "models" / "cs_detector.joblib").exists():
        pytest.skip("a real model exists in models/; the fallback path is covered elsewhere")
    assert r.returncode == 2
    r = run([str(SRC / "predict_cs.py"), "спасибо", "--model", missing, "--heuristic"], env=env)
    assert r.returncode == 0 and "heuristic" in json.loads(r.stdout)["code_switch_method"]


def test_pipeline_end_to_end_on_synthetic_data(tmp_path, synthetic_csv):
    out = {k: tmp_path / k for k in ("results", "models", "private")}
    r = run([str(SRC / "final_pipeline.py"), "--data", str(synthetic_csv), "--folds", "",
             "--results", str(out["results"]), "--models", str(out["models"]),
             "--private-out", str(out["private"]), "--bootstrap", "200", "--permutations", "200"])
    assert r.returncode == 0, r.stderr[-3000:]
    res = out["results"]
    for f in ("error_catalog.csv", "oof_predictions.csv", "hypothesis_results.csv", "final_metrics.json",
              "leakage_audit.csv", "figures/final_confusion_matrices.png",
              "figures/final_preprocessing_comparison.png", "figures/final_density_group_performance.png"):
        assert (res / f).exists(), f
    cat = pd.read_csv(res / "error_catalog.csv")
    required = {"reference_label", "predicted_label", "cs_density", "comment_length_words", "error_type",
                "linguistic_error_category", "category_verified"}
    assert required <= set(cat.columns)
    assert set(cat.error_type) <= {"false_positive", "false_negative"}
    assert ((cat.reference_label == "NO") == (cat.error_type == "false_positive")).all()
    assert not cat.category_verified.any()          # nothing is categorised without manual verification
    public_text = (res / "error_catalog.csv").read_text(encoding="utf-8") + (res / "oof_predictions.csv").read_text(encoding="utf-8")
    assert "synthetic_0" not in public_text           # raw comment IDs are not published
    assert "comment_text" not in public_text
    audit = pd.read_csv(res / "leakage_audit.csv")
    assert audit.query("scheme == 'grouped'").shared_videos.sum() == 0
    assert audit.shared_comment_ids.sum() == 0
    metrics = json.loads((res / "final_metrics.json").read_text(encoding="utf-8"))
    assert metrics["error_catalog"]["rows"] == len(cat)
    oof = pd.read_csv(res / "oof_predictions.csv")
    m = metrics["metrics"]["grouped|csaware_full"]
    assert m["FP"] + m["FN"] == len(cat)
    assert ((oof.pred_grouped_csaware_full != oof.reference_label).sum()) == len(cat)
    assert (out["models"] / "cs_detector.joblib").exists() and (out["models"] / "model_card.json").exists()
    assert (out["private"] / "error_categories_manual.csv").exists()


def test_pipeline_reports_missing_private_data(tmp_path):
    r = run([str(SRC / "final_pipeline.py"), "--data", str(tmp_path / "absent.csv")])
    assert r.returncode != 0 and "Missing private input" in r.stderr
