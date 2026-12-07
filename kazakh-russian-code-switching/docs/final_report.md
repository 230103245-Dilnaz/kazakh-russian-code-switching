# Kazakh–Russian Code-Switching Detection in YouTube Comments: Final Report

Weeks 13–15 · December 2026

## Status of this report

This report is built only on evidence that exists in the repositories:

- **Re-analysed stored results.** `results/results_overall.csv` and `results/results_by_group.csv` hold the Weeks 7–8 cross-validation results for 48 configurations. For every configuration, the pooled out-of-fold confusion matrix can be recovered exactly from those files (section 4). All numbers below come from these files or from tables derived from them by `src/historical_analysis.py`.
- **Not rerun.** The annotated comment file (`df_with_density.csv`, 6,982 comments) and the fold file (`folds.csv`) are kept outside Git and were not available for this final sprint. Neither repository nor its history contains them. As a result, the comment-level outputs (new out-of-fold predictions, row-level error catalog, significance tests, trained model file) could not be produced here. The pipeline that produces them is finished and tested: `python src/final_pipeline.py --data data/private/df_with_density.csv`. Section 9 lists exactly what it adds.

No comment text, comment ID, author identifier or annotation is invented or reproduced in this report.

## 1. Research question

Can a linear classifier detect whether an informal Kazakh–Russian YouTube comment contains code-switching, and does preprocessing that respects Kazakh orthography and adds word-level language tags help? The project focuses especially on short, heavily mixed comments.

The hypotheses are stated and evaluated in [hypothesis_evaluation.md](hypothesis_evaluation.md):

- **H1:** csaware_full beats standard preprocessing.
- **H2:** normalisation alone (csaware_text) beats standard preprocessing.
- **H3:** the gain grows with code-switching density.
- **C1:** a cost check on specificity for monolingual comments.

## 2. Data

Full details are in the [dataset card](dataset_card.md).

- 37 YouTube videos from 17 channels (public metadata in `data/sampling/`). The comments were collected through the YouTube Data API, and author identities were replaced by salted hashes.
- 7,483 collected comments; 6,982 after cleaning and annotation. 864 comments labelled UNCLEAR were removed, leaving **6,118 comments** for binary classification: **884 YES** (code-switched, 14.4%) and **5,234 NO**.
- The YES comments fall into three density groups based on annotated switches per word: CS-LOW (306), CS-MEDIUM (288) and CS-HIGH (290). NO comments form the MONO group.
- Labels: `final_code_switch` from the project annotation, which started from the heuristic pre-annotator in `src/heuristic_annotate.py`. The project states that these labels are **not a fully human-verified gold standard**. No inter-annotator agreement was measured, so none is reported.

## 3. Method

**Preprocessing variants** (`src/preprocessing.py`):

| Variant | What it does |
|---|---|
| raw | cleaned text as is |
| standard | lowercase; remove placeholders and punctuation |
| csaware_text | NFKC; keep `<URL>`/`<MENTION>`; squash repeated letters; repair Latin homoglyphs in Cyrillic words; fold Kazakh letters (қ→к, ә→а, …) |
| csaware_full | csaware_text + word-level language tags (K/R/L/U/N), tag 1–3-grams and nine numeric switch features |

The language tagger has three parts: a hard rule (a Kazakh-only letter means Kazakh), a log-odds lexicon learned from training comments labelled KAZ or RUS, and a character-n-gram Naive Bayes model for unseen words.

**Models:** TF-IDF word (1–2), char_wb (2–5) or both; logistic regression (C=10) or linear SVM (C=0.5); balanced class weights; no hyperparameter tuning.

**Evaluation:** five folds, seed 42, in two schemes. *Stratified* folds balance class × density group. *Grouped* folds keep every video in a single fold. Metrics are macro-F1 (mean and standard deviation over folds), plus accuracy within each group on pooled out-of-fold predictions. That group accuracy is specificity for MONO and recall for the CS groups.

**Leakage control.** The tagger lexicon, Naive Bayes model, vectorisers and scaler are fitted inside each training fold. The tagger is trained on the training fold's own KAZ/RUS language labels, never on test comments. Grouped CV additionally prevents comments from one video from appearing in both training and test.

Two remaining risks are now checked by the final pipeline (`results/leakage_audit.csv`):

- exact duplicate texts shared between training and test folds, with a sensitivity score excluding them;
- the tagger's training comments being tagged with a lexicon learned from those same comments. This is an optimistic-feature issue noted in notebook 02, not label leakage.

**Primary protocol (decided for the final sprint): grouped CV.** It is the stricter estimate for new videos. Stratified CV is kept as the historical protocol. The Weeks 7–8 README headline used stratified CV.

## 4. Results

### 4.1 Overall (LR, word+char; fold mean ± std)

| Preprocessing | Stratified macro-F1 | Grouped macro-F1 |
|---|---:|---:|
| raw | 0.689 ± 0.017 | 0.677 ± 0.019 |
| standard | 0.696 ± 0.011 | 0.694 ± 0.026 |
| csaware_text | 0.700 ± 0.017 | 0.690 ± 0.028 |
| **csaware_full** | **0.733 ± 0.012** | **0.711 ± 0.019** |

Over all 12 representation × model × scheme combinations, csaware_full beats standard in 12 of 12. Its gain is +0.017 to +0.038. csaware_text beats standard in only 6 of 12 (from −0.004 to +0.005). The best single configuration is csaware_full + word+char + SVM (stratified 0.734, grouped 0.714). That is less than 0.004 above LR and well inside one fold standard deviation.

![Preprocessing comparison](../results/figures/hist_preprocessing_comparison.png)

### 4.2 Confusion matrices (recovered exactly from the stored metrics)

With the class sizes known, `TP = recall × 884` and `FP = TP / precision − TP`. Each matrix was checked against an independent derivation from the per-group table (MONO specificity, and recall per CS group × group size). All 48 configurations give whole-number counts and agree exactly (`results/historical/derived_confusion_matrices.csv`).

| LR word+char | TP | FN | FP | TN | Precision YES | Recall YES | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| standard, stratified | 422 | 462 | 454 | 4,780 | 0.482 | 0.477 | 0.913 |
| csaware_full, stratified | 540 | 344 | 535 | 4,699 | 0.502 | 0.611 | 0.898 |
| standard, grouped | 444 | 440 | 521 | 4,713 | 0.460 | 0.502 | 0.900 |
| **csaware_full, grouped** | **551** | **333** | **676** | **4,558** | **0.449** | **0.623** | **0.871** |

Under the primary protocol, the final configuration finds 551 of 884 code-switched comments. However, more than half of its YES predictions (676 of 1,227) are false positives.

![Confusion matrices](../results/figures/hist_confusion_matrices.png)

### 4.3 Density groups

| Group (n) | standard → csaware_full, stratified | standard → csaware_full, grouped |
|---|---|---|
| MONO (5,234), specificity | 0.913 → 0.898 (−0.015) | 0.900 → 0.871 (−0.030) |
| CS-LOW (306), recall | 0.526 → 0.647 (+0.121) | 0.546 → 0.686 (+0.141) |
| CS-MEDIUM (288), recall | 0.469 → 0.583 (+0.115) | 0.493 → 0.590 (+0.097) |
| CS-HIGH (290), recall | 0.434 → 0.600 (+0.166) | 0.466 → 0.590 (+0.124) |

Recall rises in every density group. The gain does not grow steadily with density: MEDIUM gains least in both schemes. The 95% Wilson intervals for each group's recall are roughly ±0.05 wide (`results/historical/group_counts.csv`), so the group differences in gain are within the uncertainty.

![Density groups](../results/figures/hist_density_group_performance.png)
![Gain by density](../results/figures/hist_gain_by_density.png)

## 5. Hypotheses

The full evaluation is in [hypothesis_evaluation.md](hypothesis_evaluation.md).

| | Verdict on available evidence |
|---|---|
| H1 csaware_full > standard | **Supported in direction** (12/12 configurations). Under grouped CV the LR word+char gain (+0.017) is smaller than the fold standard deviation (0.026). A formal paired test needs the comment-level rerun. |
| H2 csaware_text > standard | **Not supported** (6/12; +0.004 stratified, −0.004 grouped) |
| H3 gain grows with density | **Not supported** as stated. The gain is broad across all densities and smallest for MEDIUM. |
| C1 cost on MONO | **Observed:** specificity −0.015 (stratified) and −0.030 (grouped), i.e. 81 and 155 extra false positives |

## 6. Error analysis

The details and the linguistic coding scheme are in [error_analysis.md](error_analysis.md). In summary, for the final configuration under grouped CV:

- 333 false negatives: 96 in CS-LOW, 118 in CS-MEDIUM and 119 in CS-HIGH.
- 676 false positives, all in MONO.

The row-level catalog `results/error_catalog.csv` is generated by the pipeline. In this repository it contains the column schema only, because the comment-level predictions do not exist without the private file. Linguistic error categories are filled only for rows that a person has checked and marked as verified. None are filled now.

## 7. Inconsistencies found and how they were resolved

`results/historical/consistency_checks.csv` holds the full list.

1. **Weeks 7–8 report:** "Same ordering under grouped CV" does not hold. Under grouped CV, csaware_text (0.690) is below standard (0.694). Only the end points keep their order.
2. **Weeks 7–8 report:** the gain is said to be "largest on MEDIUM/HIGH density groups". The stored numbers show the smallest gain for MEDIUM in both schemes. HIGH is largest only under stratified CV, and under grouped CV LOW is largest.
3. **Notebook 03 conclusions:** "the ordering of methods is the same … across representations and models" holds for csaware_full vs standard (12/12), not for csaware_text vs standard (6/12).
4. **Weeks 7–8 report:** the 1.5-point MONO specificity cost is correct for stratified CV. The grouped-CV cost (about 3 points) was not reported.
5. **Notebook 03** read `results_*.csv` from the private data folder rather than `results/`. This is fixed (one line).
6. **Notebook 02** says `evaluation.py` was unavailable and uses its own settings (C=1, default `min_df`, cross-fitted training tags). Its re-run numbers form a **separate protocol** and must not be mixed with `results_overall.csv`.
7. **`results_by_group.csv`:** the per-group `macro_f1` and `precision_YES` columns are degenerate in single-class groups (precision is 0 in MONO and 1 in CS groups). Only accuracy is meaningful there.
8. **Partner repository:** 0.711 is described there as the score of "Dilnaz's trained detector". It is a cross-validation estimate of a configuration; no trained model file existed. The partner's combined command uses the heuristic pre-annotator, which its README states correctly.
9. **No separate paper manuscript** exists in either repository. The comparison above covers the README, the Weeks 7–8 report, the notebooks and the partner's report.

The historical numbers in README, the Weeks 7–8 report and the partner documents (0.689 / 0.696 / 0.700 / 0.733 stratified; 0.711 vs 0.694 grouped; the group accuracies) all match the stored tables.

## 8. Final detector and tools

- **Final configuration** (fixed in advance, not tuned): csaware_full + TF-IDF word+char + logistic regression (C=10, balanced). Logistic regression was chosen over the marginally higher SVM because it gives probabilities, which the sentiment project and the CLI need. The CV estimate of a configuration chosen from the same folds is slightly optimistic.
- `src/cs_detector.py`: fold-safe `fit`, `predict`, `predict_proba_yes`, `explain`, and a portable `save`/`load`. A test confirms that its predictions are identical to the `evaluation.py` path. The saved file holds only scikit-learn and built-in objects, and the n-grams pruned by `min_df` are deleted so that single-comment fragments are not stored.
- `src/predict_cs.py`: command-line prediction for one or many comments (JSON or CSV output, optional per-token tags).
- `src/sentiment_adapter.py`: a drop-in `annotate()` for the shared sentiment project. It returns the same keys as the heuristic pre-annotator plus a probability and the method used. `integration/sentiment_repo.patch` applies it to the partner repository; it was tested there with the partner's own `python -m src combined` command.
- `models/`: the model file is written by the pipeline and is **not present yet** (see `models/README.md`).

## 9. What the rerun adds

`python src/final_pipeline.py --data data/private/df_with_density.csv --folds data/private/folds.csv` produces:

- a check that the counts match 6,118 / 884 / 5,234 and that the folds match `folds.csv`, plus the leakage audit;
- out-of-fold predictions for four preprocessing variants × two schemes, and a reproduction check against `results_overall.csv` (tolerance 0.0005);
- paired bootstrap CIs, paired permutation tests with Holm correction and McNemar tests for H1–H2, bootstrap CIs for H3 and C1, and duplicate sensitivity;
- `results/error_catalog.csv` (no text, pseudonymous IDs), `data/private/error_catalog_with_text.csv`, and a template for manual coding;
- `results/figures/final_*.png`, `results/final_metrics.json`, `results/hypothesis_results.csv`;
- `models/cs_detector.joblib` and `models/model_card.json`.

`--full-grid` also reruns all 48 stored configurations with the unchanged `evaluation.py`.

## 10. Limitations

- The labels come from heuristic pre-annotation and are not a fully verified gold standard. Annotation agreement is unmeasured. Known inconsistencies: 19 YES comments with zero annotated switches, and 8 NO comments with MEDIUM/HIGH density.
- Single seed, untuned hyperparameters, linear models only, no transformer baseline.
- Precision for YES is below 0.5 under grouped CV. At a 14% base rate the detector is a screening tool, not a labeller.
- The tagger is crude: the Spearman correlation between predicted and annotated switches is 0.36 (from the Weeks 7–8 report; not re-verifiable without the data). Latin-script Kazakh and Russian are tagged L, not transliterated.
- The density groups hold about 300 comments each, so subgroup differences of about 0.05 cannot be distinguished.
- 37 videos from 17 channels; results may not transfer to other genres or platforms.
- The comparisons are descriptive until the comment-level rerun.

## 11. Conclusion

Adding word-level language-tag features is the only preprocessing change that consistently improves detection. It improves macro-F1 in all 12 stored configurations and raises recall by about 0.10–0.17 in every density group, at a cost of 1.5–3 points of specificity on monolingual comments. Normalisation alone does not help. The benefit is not concentrated in heavily mixed comments. Under the stricter video-grouped protocol the gain is small relative to fold variability, so the final rerun's paired tests are needed to confirm it. The finished pipeline, CLI and sentiment adapter make that rerun a single command.
