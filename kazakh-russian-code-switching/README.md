# Kazakh–Russian Code-Switching in YouTube Comments

Binary detection of Kazakh–Russian code-switching (YES/NO) in informal bilingual YouTube comments. The study compares four preprocessing variants: raw, standard, code-switch-aware normalisation (csaware_text), and csaware_text plus word-level language-tag features (csaware_full). Each variant is tested with TF-IDF representations and linear classifiers.

**Final report:** [docs/final_report.md](docs/final_report.md) · [Dataset card](docs/dataset_card.md) · [Hypotheses](docs/hypothesis_evaluation.md) · [Error analysis](docs/error_analysis.md) · [Weeks 13–15 checklist](docs/final_sprint.md)

## Status (Weeks 13–15)

- The results below come from the stored Weeks 7–8 result tables. In the final sprint they were re-analysed and checked for consistency. The pooled confusion matrices of all 48 configurations were recovered exactly from those tables.
- The annotated comment file (`df_with_density.csv`) is private and was not available for the final sprint, so the comment-level rerun is **ready but not yet run**. That rerun produces out-of-fold predictions, the row-level error catalog, paired significance tests and the saved model. Command: `python src/final_pipeline.py --data data/private/df_with_density.csv`.

## Data

- 37 videos from 17 channels; 7,483 collected comments; 6,982 after cleaning and annotation.
- **6,118** comments are usable for binary classification (**884 YES**, **5,234 NO**) after removing 864 UNCLEAR.
- Density groups of the YES comments: CS-LOW 306, CS-MEDIUM 288, CS-HIGH 290.
- Five-fold CV, seed 42: stratified (class × density) and video-grouped (no video in both training and test). **Grouped CV is the primary protocol.**
- The labels come from heuristic pre-annotation and are not a fully human-verified gold standard. Annotation agreement was not measured.

## Method

| Variant | Description |
|---|---|
| raw | cleaned text as is |
| standard | lowercase, remove placeholders and punctuation |
| csaware_text | NFKC, `<URL>`/`<MENTION>` placeholders, repeat squashing, homoglyph repair, Kazakh-letter folding |
| csaware_full | csaware_text + word-level language tags (K/R/L/U/N), tag n-grams, numeric switch features |

The language tagger (a Kazakh-letter rule, a log-odds lexicon and a character n-gram Naive Bayes model) is fitted **inside each training fold**, as are the vectorisers and scaler. Models: TF-IDF word (1–2) and/or char_wb (2–5) with logistic regression or linear SVM, balanced class weights, no tuning.

## Results (stored Weeks 7–8 results; LR, word+char; macro-F1 mean ± std over 5 folds)

| Preprocessing | Stratified CV | Grouped CV (primary) |
|---|---:|---:|
| raw | 0.689 ± 0.017 | 0.677 ± 0.019 |
| standard | 0.696 ± 0.011 | 0.694 ± 0.026 |
| csaware_text | 0.700 ± 0.017 | 0.690 ± 0.028 |
| **csaware_full** | **0.733 ± 0.012** | **0.711 ± 0.019** |

Final configuration under grouped CV (csaware_full, LR): 551 of 884 code-switched comments found (recall 0.623, precision 0.449), with 676 false positives among 5,234 monolingual comments (specificity 0.871).

| Hypothesis | Verdict on the available evidence |
|---|---|
| H1 csaware_full > standard | supported in direction (12/12 configurations); under grouped CV the gain (+0.017) is smaller than the fold std (0.026), so a paired test is pending |
| H2 csaware_text > standard | not supported (+0.004 stratified, −0.004 grouped) |
| H3 gain grows with density | not supported: recall gains of +0.10 to +0.17 in every group, smallest for MEDIUM |
| C1 specificity cost on MONO | observed: −0.015 stratified, −0.030 grouped |

![Preprocessing comparison](results/figures/hist_preprocessing_comparison.png)
![Density groups](results/figures/hist_density_group_performance.png)
![Confusion matrices](results/figures/hist_confusion_matrices.png)

Corrections to earlier statements are listed in [final report §7](docs/final_report.md#7-inconsistencies-found-and-how-they-were-resolved). For example, the method ordering is *not* the same under grouped CV, and the gain is *not* largest for MEDIUM density.

## Structure

```text
src/
  preprocessing.py        standard and code-switch-aware preprocessing, language tagger
  evaluation.py           Weeks 7-8 experiment grid (unchanged)
  cs_detector.py          final detector: fit / predict / save / load
  final_pipeline.py       leak-checked rerun, OOF predictions, stats, error catalog, figures, model
  predict_cs.py           command-line prediction
  sentiment_adapter.py    drop-in annotate() for the shared sentiment project
  historical_analysis.py  re-analysis of the stored result tables
  check_consistency.py    checks every reported number against the result files
  dataparser.py, heuristic_annotate.py   collection and heuristic pre-annotation
notebooks/                cleaning, corpus analysis, experiment analysis (outputs cleared)
results/                  stored results, historical/ derived tables, figures/, error_catalog.csv
models/                   trained detector (written by the pipeline) and model card
integration/              patch that connects the detector to the sentiment repository
docs/                     final report, dataset card, hypotheses, error analysis, checklist
data/sampling/            public video metadata; data/private/ is local only (ignored by Git)
tests/                    pytest suite (synthetic fixture data only)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python src/historical_analysis.py      # derived tables + hist_* figures from the stored results
python src/check_consistency.py        # documentation numbers vs result files
python -m pytest -q                    # 16 tests

# With the private annotated file in data/private/:
python src/final_pipeline.py --data data/private/df_with_density.csv --folds data/private/folds.csv
python src/final_pipeline.py --data data/private/df_with_density.csv --full-grid   # also rerun all 48 configs
```

### Predict a new comment

```bash
python src/predict_cs.py "Рахмет, очень красиво получилось" --explain
python src/predict_cs.py --file comments.csv --text-column comment_text_clean --out predictions.csv
```

This needs `models/cs_detector.joblib` from the pipeline. With `--heuristic`, the unvalidated heuristic pre-annotator is used instead, and the output says so.

### Use in the sentiment project

Copy `src/cs_detector.py` and `src/sentiment_adapter.py` to `partner/src/` and the model to `partner/models/`, or apply `integration/sentiment_repo.patch`. Then `from partner.src.sentiment_adapter import annotate` replaces the heuristic `annotate` and returns the same keys plus `code_switch_probability` and `code_switch_method`. This was tested with the partner's `python -m src combined "…"`.

### Collection (optional)

Set `YOUTUBE_API_KEY` and a private random `ANON_SALT` in the shell before running `python src/dataparser.py`. Never commit secrets.

## Limitations

- The labels are not a fully verified gold standard, and annotation agreement is unmeasured.
- Single seed, untuned linear models, no transformer baseline.
- YES precision is below 0.5 under grouped CV. Treat predictions as screening, not labels.
- Density groups of about 300 comments cannot resolve differences of about 0.05.
- 37 videos from 17 channels.
- The comparisons above are descriptive until the comment-level rerun.
- No licence to redistribute comment text is assumed, so comment-level data, text-bearing outputs and (by default) the model file stay out of Git.
