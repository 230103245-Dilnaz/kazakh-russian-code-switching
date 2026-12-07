# Kazakh–Russian Code-Switching in YouTube Comments

Binary detection of Kazakh–Russian code-switching (YES/NO) in informal bilingual YouTube comments. The study compares four preprocessing variants: raw, standard, code-switch-aware normalisation (csaware_text), and csaware_text plus word-level language-tag features (csaware_full). Each variant is tested with TF-IDF representations and linear classifiers. The project delivers a saved detector, a command-line tool and an adapter for the partner's sentiment project.

**Final report:** [docs/final_report.md](docs/final_report.md) · [Dataset card](docs/dataset_card.md) · [Hypotheses](docs/hypothesis_evaluation.md) · [Error analysis](docs/error_analysis.md) · [Weeks 13–15 checklist](docs/final_sprint.md)

## Data

- 37 videos from 17 channels; 7,483 collected comments; 6,982 in the annotated file.
- **6,118** comments are usable for binary classification (**884 YES**, **5,234 NO**) after removing 864 UNCLEAR.
- Density groups of the YES comments, by annotated switches as a percent of words: CS-LOW 306, CS-MEDIUM 288, CS-HIGH 290.
- Five-fold CV, seed 42. **Video-grouped CV (no video in both training and test) is the primary protocol**; stratified CV is reported as the historical protocol.
- The labels come from heuristic pre-annotation and are not a fully human-verified gold standard. Annotation agreement was not measured.
- The comment-level data is private and is not in this repository.

## Method

| Variant | Description |
|---|---|
| raw | cleaned text as is |
| standard | lowercase, remove placeholders and punctuation |
| csaware_text | NFKC, `<URL>`/`<MENTION>` placeholders, repeat squashing, homoglyph repair, Kazakh-letter folding |
| csaware_full | csaware_text + word-level language tags (K/R/L/U/N), tag n-grams, numeric switch features |

The language tagger (a Kazakh-letter rule, a log-odds lexicon and a character n-gram Naive Bayes model), the vectorisers and the scaler are fitted **inside each training fold**. Models: TF-IDF word (1–2) and/or char_wb (2–5) with logistic regression or linear SVM, balanced class weights, no tuning.

Statistics: paired bootstrap CIs, paired permutation tests with Holm correction, and McNemar tests.

## Results (final rerun on the original data; LR, word+char)

| Preprocessing | Grouped CV, macro-F1 (primary) | Stratified CV, macro-F1 |
|---|---:|---:|
| raw | 0.677 ± 0.019 | 0.689 ± 0.017 |
| standard | 0.694 ± 0.026 | 0.696 ± 0.011 |
| csaware_text | 0.690 ± 0.028 | 0.700 ± 0.017 |
| **csaware_full (final detector)** | **0.712 ± 0.019** | **0.732 ± 0.012** |

Values are mean ± std over 5 folds.

**Final detector on unseen videos (grouped CV).** It finds 552 of 884 code-switched comments (recall 0.624) and raises 672 false alarms on 5,234 monolingual comments. Precision is 0.451 and specificity 0.872.

| Hypothesis | Result (grouped CV) | Verdict |
|---|---|---|
| H1 csaware_full > standard | macro-F1 +0.018 [95% CI +0.003, +0.034], p_Holm = 0.034 | **supported** |
| H2 csaware_text > standard | −0.004 [−0.014, +0.006] | **not supported** |
| H3 gain larger for denser mixing | MEDIUM − LOW −0.043, HIGH − LOW −0.023 (CIs include 0) | **not supported** |
| C1 cost on monolingual comments | specificity −0.029 [−0.038, −0.020] | **cost confirmed** |

**Main error patterns:**

- Monolingual Russian comments are over-flagged (false-positive rate 0.236, against 0.090 for Kazakh).
- 79% of false positives come from the tagger marking both languages.
- Switches are missed when the tagger sees only one language.

The rerun reproduces all raw, standard and csaware_text results from Weeks 7–8 exactly. csaware_full differs by at most 0.0019 because of floating-point sensitivity (final report §4). Earlier statements corrected by the rerun are listed in [final report §8](docs/final_report.md#8-inconsistencies-found-and-resolved).

![Preprocessing comparison](results/figures/final_preprocessing_comparison.png)
![Density groups](results/figures/final_density_group_performance.png)
![Confusion matrices](results/figures/final_confusion_matrices.png)
![Errors by length](results/figures/final_error_rate_by_length.png)

## Structure

```text
src/
  preprocessing.py        standard and code-switch-aware preprocessing, language tagger
  evaluation.py           Weeks 7-8 experiment grid (unchanged)
  cs_detector.py          final detector: fit / predict / save / load
  final_pipeline.py       leak-checked rerun, OOF predictions, stats, error catalog, figures, model
  predict_cs.py           command-line prediction
  sentiment_adapter.py    drop-in annotate() for the shared sentiment project
  historical_analysis.py  re-analysis of the stored Weeks 7-8 tables
  check_consistency.py    checks every reported number against the result files
  dataparser.py, heuristic_annotate.py   collection and heuristic pre-annotation
notebooks/                cleaning, corpus analysis, experiment analysis (outputs cleared)
results/
  results_overall.csv, results_by_group.csv   stored Weeks 7-8 results (unchanged)
  final_metrics.json, hypothesis_results.csv  final run
  oof_predictions.csv, error_catalog.csv      out-of-fold predictions and errors (no text, pseudonymous IDs)
  error_breakdown.csv, final_*_metrics.csv, leakage_audit.csv, duplicate_sensitivity.csv
  reproduction/           rerun of the 48-configuration grid and comparison with the stored tables
  historical/             tables derived from the stored results
  figures/                final_* (rerun), hist_* (stored results), fig_* (Weeks 7-8)
models/                   model_card.json, README; cs_detector.joblib is local (see models/README.md)
integration/              patch that connects the detector to the sentiment repository
docs/                     final report, dataset card, hypotheses, error analysis, checklist
data/sampling/            public video metadata; data/private/ is local only (ignored by Git)
tests/                    pytest suite (synthetic fixture data only)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Place df_with_density.csv in data/private/ (it is not in Git), then:
python src/final_pipeline.py --data data/private/df_with_density.csv --full-grid   # ~10 min on CPU
python src/historical_analysis.py      # tables and hist_* figures from the stored Weeks 7-8 results
python src/check_consistency.py        # documentation numbers vs result files
python -m pytest -q                    # 16 tests
```

### Predict a new comment

```bash
python src/predict_cs.py "Бүгін керемет күн болды, спасибо всем" --explain
python src/predict_cs.py --file comments.csv --text-column comment_text_clean --out predictions.csv
```

This needs `models/cs_detector.joblib`, which is created by the pipeline. With `--heuristic`, the unvalidated heuristic pre-annotator is used instead when no model exists, and the output says so.

### Use in the sentiment project

Copy `src/cs_detector.py` and `src/sentiment_adapter.py` to `partner/src/` and the model to `partner/models/`, or apply `integration/sentiment_repo.patch`. Then `from partner.src.sentiment_adapter import annotate` replaces the heuristic `annotate` and returns the same keys plus `code_switch_probability` and `code_switch_method`.

This was tested with the partner's `python -m src combined` and `combined-report`. On their 245-comment sentiment holdout, the detector predicts 104 YES and 141 NO, an exploratory grouping (`results/sentiment_integration_check.json`).

### Collection (optional)

Set `YOUTUBE_API_KEY` and a private random `ANON_SALT` in the shell before running `python src/dataparser.py`. Never commit secrets.

## Limitations

- The labels are not a fully verified gold standard, and agreement is unmeasured. Errors concentrate in lower-confidence annotations.
- Single seed, untuned linear models, no transformer baseline. The final configuration was selected on the same folds, so its estimate is slightly optimistic.
- YES precision is 0.451 on unseen videos. Treat predictions as screening, not as labels.
- The tagger is weak: its Spearman correlation with annotated switches is 0.355.
- Density groups of about 300 comments cannot resolve differences below about 0.08.
- 37 videos from 17 channels.
- Linguistic error categories await manual verification.
- No licence to redistribute comment text is assumed, so comment-level data, text-bearing outputs and (by default) the model file stay out of Git.
