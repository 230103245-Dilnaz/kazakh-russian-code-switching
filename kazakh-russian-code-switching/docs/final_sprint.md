# Final sprint (Weeks 13–15): plan, evidence and completion checklist

## Weeks 13–15 plan

The joint project plan assigns these weeks to research finalisation:

- **Week 13:** dataset documentation and the evaluation protocol.
- **Week 14:** the preprocessing pipeline and the final experiments.
- **Week 15:** error and density analysis, model finalisation, the final report and the presentation.

The sprint brief adds the items 1–15 below.

**Blocking input:** the annotated comment file `data/private/df_with_density.csv` (and optionally `folds.csv`) was not available. It is in neither repository nor in their Git histories. Every item that needs comment-level data is implemented and tested, and runs with one command once that file is placed in `data/private/`:

```bash
python src/final_pipeline.py --data data/private/df_with_density.csv --folds data/private/folds.csv
```

Status key: **Done** · **Done (stored results)**: completed from the stored aggregate results · **Ready, needs data**: code finished and tested, output requires the private file · **Owner**: an action only you can take.

## Completion checklist

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Inspect code, notebooks, data, results and documentation | Done | Both repositories and their Git histories were reviewed; final report §7 |
| 2 | Locate the labeled data, density groups and CV folds | Done: **files missing** | Missing: `df_with_density.csv`, `folds.csv`, `comments_raw.jsonl` (dataset card, "Files expected"). The density-group sizes and fold scheme were recovered from stored results and code |
| 3 | Identify paper vs GitHub inconsistencies; keep protocols separate | Done | Final report §7; `results/historical/consistency_checks.csv`. Notebook 02's protocol is kept separate; no manuscript exists in either repository |
| 4 | Reproduce experiments on original data; prevent leakage | Ready, needs data | `final_pipeline.py` reruns the reference protocol, compares it with `results_overall.csv` (±0.0005) and can rerun the full 48-configuration grid (`--full-grid`). Leakage audit covers videos, IDs and duplicate texts; all learned steps are fitted per fold |
| 5 | Final ML pipeline and saved model | Pipeline done; model ready, needs data | `src/cs_detector.py`, `src/final_pipeline.py`. The model is written to `models/cs_detector.joblib` with `model_card.json` |
| 6 | Out-of-fold predictions and a real error catalog with the six fields | Ready, needs data (schema done) | `results/oof_predictions.csv`, `results/error_catalog.csv` (reference label, predicted label, density, length, FP/FN, verified category); manual coding procedure in `error_analysis.md` |
| 7 | Confusion matrices, preprocessing comparison and density-group charts | Done (stored results) + ready for rerun | `results/figures/hist_confusion_matrices.png`, `hist_preprocessing_comparison.png`, `hist_density_group_performance.png`, `hist_gain_by_density.png`; the rerun adds `final_*.png` |
| 8 | Evaluate the original hypotheses on actual results | Done (descriptive); confirmatory tests ready | `docs/hypothesis_evaluation.md`; the rerun writes `results/hypothesis_results.csv` |
| 9 | Finalise dataset documentation and the preprocessing pipeline | Done | `docs/dataset_card.md`; `src/preprocessing.py` unchanged; the detector reuses it |
| 10 | Prepare the listed files | Done | `docs/final_report.md`, `dataset_card.md`, `final_sprint.md`, `hypothesis_evaluation.md`, `error_analysis.md`, `results/error_catalog.csv` (schema), `results/figures/`, `models/` (README; model file after the run) |
| 11 | CLI for new comments | Done | `python src/predict_cs.py "comment"`; tested with a model trained on a synthetic fixture |
| 12 | Compatibility with the sentiment project | Done | `src/sentiment_adapter.py` (drop-in `annotate`); `integration/sentiment_repo.patch`, tested with the partner's `python -m src combined` |
| 13 | README: method, actual results, reproduction, limitations | Done | `README.md` |
| 14 | Completion checklist | Done | this file |
| 15 | Tests and number consistency | Done | `pytest`: 16 tests pass; `python src/check_consistency.py` passes for every three-decimal number in README and docs |
| – | Human–human agreement for code-switch labels | **Not measured** | No second annotation exists; none is reported |
| – | Manual linguistic coding of errors | Owner, after the run | `data/private/error_categories_manual.csv` template |
| – | Presentation / video recording | Owner | Use final report §4–§6 and the `hist_*` figures |

## Steps once the data file is available (about 15 minutes of compute)

1. Copy `df_with_density.csv` (and `folds.csv`) into `data/private/`.
2. Run `python src/final_pipeline.py --data data/private/df_with_density.csv --folds data/private/folds.csv`. Add `--full-grid` to rerun all 48 stored configurations.
3. Check `results/reproduction/reproduction_check.csv`: every row should be within 0.0005. If not, the data or folds differ from Weeks 7–8; report both.
4. Read `results/final_metrics.json → hypotheses`. If a verdict differs from `docs/hypothesis_evaluation.md`, update that file, the README and the final report.
5. Code the errors (`docs/error_analysis.md`), then rerun to merge the categories.
6. Review `models/README.md` before deciding whether to commit the model file.
7. Run `python src/check_consistency.py` and `pytest`.
