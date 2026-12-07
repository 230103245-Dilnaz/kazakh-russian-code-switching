# Final sprint (Weeks 13–15): plan, evidence and completion checklist

## Weeks 13–15 plan

The joint project plan assigns these weeks to research finalisation:

- **Week 13:** dataset documentation and the evaluation protocol.
- **Week 14:** the preprocessing pipeline and the final experiments.
- **Week 15:** error and density analysis, model finalisation, the final report and the presentation.

The sprint brief adds items 1–15 below. The final run used the original annotated file (`data/private/df_with_density.csv`; SHA-256 `7e77da34…`), which stays out of Git.

Status key: **Done** · **Owner**: an action only you can take.

## Completion checklist

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Inspect code, notebooks, data, results and documentation | Done | Both repositories and their histories were reviewed; final report §8 |
| 2 | Locate the labeled data, density groups and CV folds | Done | `df_with_density.csv` supplied by the owner; counts confirmed. Folds regenerated with seed 42; identical to the Weeks 7–8 folds, as shown by the exact reproduction of 36 configurations. `folds.csv` itself was not supplied |
| 3 | Identify paper vs GitHub inconsistencies; keep protocols separate | Done | Final report §8; `results/historical/consistency_checks.csv`. Stored, rerun and notebook-02 numbers are kept apart |
| 4 | Reproduce experiments on original data; prevent leakage | Done | 48-configuration rerun: 37 exact, 11 csaware_full within 0.0019 (numerical sensitivity, §4). `results/leakage_audit.csv`: 0 shared videos (grouped), 0 shared IDs; duplicate sensitivity in `results/duplicate_sensitivity.csv` |
| 5 | Final ML pipeline and saved model | Done | `src/final_pipeline.py`, `src/cs_detector.py`; `models/cs_detector.joblib` (local; publication is your decision), `models/model_card.json` |
| 6 | Out-of-fold predictions and a real error catalog | Done (categories pending) | `results/oof_predictions.csv` (6,118 rows × 2 schemes × 4 variants); `results/error_catalog.csv` (1,004 errors: reference, prediction, density, length, FP/FN). Linguistic categories need manual verification |
| 7 | Confusion matrices, preprocessing comparison and density-group charts | Done | `results/figures/final_confusion_matrices.png`, `final_preprocessing_comparison.png`, `final_density_group_performance.png`, `final_error_rate_by_length.png`; historical `hist_*.png` |
| 8 | Evaluate the original hypotheses | Done | `docs/hypothesis_evaluation.md`, `results/hypothesis_results.csv`: H1 supported, H2 not, H3 not, C1 cost confirmed |
| 9 | Finalise dataset documentation and the preprocessing pipeline | Done | `docs/dataset_card.md`; `src/preprocessing.py` unchanged; the detector reproduces `evaluation.py` exactly |
| 10 | Prepare the listed files | Done | `docs/final_report.md`, `dataset_card.md`, `final_sprint.md`, `hypothesis_evaluation.md`, `error_analysis.md`, `results/error_catalog.csv`, `results/figures/`, `models/` |
| 11 | CLI for new comments | Done | `python src/predict_cs.py "comment" [--explain]`; batch mode with `--file` |
| 12 | Compatibility with the sentiment project | Done | `src/sentiment_adapter.py`; `integration/sentiment_repo.patch`; tested with the partner's `combined` and `combined-report` commands (`results/sentiment_integration_check.json`) |
| 13 | README: method, actual results, reproduction, limitations | Done | `README.md` |
| 14 | Completion checklist | Done | this file |
| 15 | Tests and number consistency | Done | `pytest`: 16 tests; `python src/check_consistency.py` checks every three-decimal number in README and docs against the result files |
| – | Human–human agreement for code-switch labels | **Not measured** | No second annotation exists; none is reported |
| – | Manual linguistic coding of errors | Owner | `data/private/error_categories_manual.csv`; procedure in `docs/error_analysis.md` |
| – | Decide whether to publish the model file | Owner | `models/README.md`, privacy review |
| – | Presentation / video recording | Owner | Final report §5–§7 and the `final_*` figures |

## Reproduce

```bash
python src/final_pipeline.py --data data/private/df_with_density.csv --full-grid   # about 10 minutes on CPU
python src/check_consistency.py
python -m pytest -q
```
