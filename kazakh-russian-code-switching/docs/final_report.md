# Kazakh–Russian Code-Switching Detection in YouTube Comments: Final Report

Weeks 13–15 · December 2026

## Summary

Code-switch detection was rerun on the original annotated file (6,982 comments; SHA-256 `7e77da34…`) under a leak-checked protocol.

- **Main result.** Adding word-level language-tag features (csaware_full) is the only preprocessing change that improves detection. Under video-grouped cross-validation, macro-F1 rises from 0.694 to 0.712 (Δ +0.018, 95% CI [+0.003, +0.034], Holm-corrected p = 0.034). Under stratified CV it rises from 0.696 to 0.732 (Δ +0.036).
- **Text normalisation alone** does not help (Δ −0.004 under grouped CV).
- **No density effect.** The recall gain does not grow with code-switching density.
- **Cost.** The gain comes with lower specificity on monolingual comments (−0.029).
- **Final detector.** It finds 62% of code-switched comments in unseen videos at 45% precision. It is saved with a model card, a command-line tool and an adapter for the shared sentiment project.

## 1. Research question

Can a linear classifier detect whether an informal Kazakh–Russian YouTube comment contains code-switching, and does preprocessing that respects Kazakh orthography and adds word-level language tags help, especially for heavily mixed comments? The hypotheses are H1–H3, plus a cost check C1; see [hypothesis_evaluation.md](hypothesis_evaluation.md).

## 2. Data

Full details are in the [dataset card](dataset_card.md).

- 37 videos from 17 channels; 7,483 collected comments; 6,982 in the annotated file.
- 864 comments labelled UNCLEAR are removed, leaving **6,118 comments: 884 YES (14.4%) and 5,234 NO**. The rerun confirmed every count.
- Density groups of YES comments are based on the annotated `code_switch_density` (percent of words): CS-LOW 306, CS-MEDIUM 288, CS-HIGH 290. NO comments form MONO.
- Labels (`final_code_switch`) started from heuristic pre-annotation and are not a fully human-verified gold standard. **No inter-annotator agreement exists.**
- Known label inconsistencies are kept as labelled: 19 YES comments with zero annotated switches, and 8 NO comments with MEDIUM or HIGH density.

## 3. Method

| Variant | Description |
|---|---|
| raw | cleaned text as is |
| standard | lowercase; remove placeholders and punctuation |
| csaware_text | NFKC; `<URL>`/`<MENTION>` tokens; squash repeated letters; repair Latin homoglyphs; fold Kazakh letters (қ→к, ә→а, …) |
| csaware_full | csaware_text + word-level language tags K/R/L/U/N, tag 1–3-grams, nine numeric switch features |

The language tagger combines three parts:

- a hard rule: a Kazakh-only letter marks a token as Kazakh;
- a log-odds lexicon learned from training comments labelled KAZ or RUS;
- a character n-gram Naive Bayes model for unseen words.

Representations are TF-IDF word (1–2), char_wb (2–5) or both. Classifiers are logistic regression (C=10) or linear SVM (C=0.5), with balanced class weights and no tuning.

**Protocol.** Five folds, seed 42. *Grouped* folds (StratifiedGroupKFold by video) are the **primary protocol**. *Stratified* folds (class × density) are the historical protocol. The metric is macro-F1, reported as the mean ± std over folds and as the pooled out-of-fold score. Within each group, accuracy is specificity for MONO and recall for the CS groups.

**Statistics.**

- Paired bootstrap over comments (2,000 resamples) for confidence intervals.
- Paired permutation test (10,000 swaps) for macro-F1 differences, with Holm correction over H1 and H2 under the primary protocol.
- Exact McNemar test for accuracy.
- Wilson intervals for group rates.

The decision rules were fixed before the comment-level run.

**Leakage control** (`results/leakage_audit.csv`):

- The tagger, Naive Bayes model, vectorisers and scaler are fitted inside each training fold. The tagger learns only from the training fold's own KAZ/RUS labels.
- Grouped folds: 0 videos shared between training and test. Both schemes: 0 comment IDs shared.
- Duplicate texts: 180 test comments (grouped) and 261 (stratified) have an exact normalised duplicate in the training part. Excluding them lowers every score by 0.002–0.004 and does not change any comparison (`results/duplicate_sensitivity.csv`).

## 4. Reproduction of the Weeks 7–8 results

The full 48-configuration grid was rerun with the unchanged `evaluation.py` (`results/reproduction/full_grid_comparison.csv`):

- **All 36 raw, standard and csaware_text configurations reproduce exactly.** This confirms that the data and the regenerated seed-42 folds are identical to the Weeks 7–8 ones.
- **11 of 12 csaware_full configurations differ by at most 0.0019** in fold-mean macro-F1 (for example, stratified LR word+char 0.7326 → 0.7315; grouped 0.7109 → 0.7121). The cause is numerical. Logistic regression and SVM on the csaware_full features are sensitive at the last floating-point digit: perturbing the feature matrix by 2×10⁻¹⁶ (building it with `fit` + `transform` instead of `fit_transform`) flipped 5 of 1,223 test predictions in one fold. Library versions differ from the original run (Python 3.13, scikit-learn 1.9.1).
- **The final detector reproduces `evaluation.py` bit for bit** (0 differing predictions in all 10 folds).
- **Tagger validation:** Spearman correlation between predicted and annotated switches 0.355 (report: 0.36); between predicted switch rate and annotated density 0.324.

**Reading rule:** stored Weeks 7–8 numbers stay in `results/results_overall.csv`. The final numbers below come from the rerun (`results/final_metrics.json`). They agree to within 0.002.

## 5. Results

### 5.1 Preprocessing comparison (LR, word+char)

| Preprocessing | Grouped: fold mean ± std | Grouped: pooled [95% CI] | Stratified: fold mean ± std | Stratified: pooled [95% CI] |
|---|---:|---:|---:|---:|
| raw | 0.677 ± 0.019 | 0.677 [0.662, 0.693] | 0.689 ± 0.017 | 0.689 [0.673, 0.705] |
| standard | 0.694 ± 0.026 | 0.694 [0.679, 0.709] | 0.696 ± 0.011 | 0.696 [0.679, 0.712] |
| csaware_text | 0.690 ± 0.028 | 0.690 [0.674, 0.705] | 0.700 ± 0.017 | 0.700 [0.684, 0.717] |
| **csaware_full** | **0.712 ± 0.019** | **0.712 [0.697, 0.727]** | **0.732 ± 0.012** | **0.732 [0.717, 0.747]** |

Across all 12 representation × model × scheme combinations, csaware_full beats standard in 12 and csaware_text beats standard in 6 (`results/historical/preprocessing_deltas.csv`). The best single configuration, csaware_full + SVM, is less than 0.004 above LR. LR is kept because it outputs probabilities.

![Preprocessing comparison](../results/figures/final_preprocessing_comparison.png)

### 5.2 Final detector: confusion matrices

| csaware_full, LR word+char | TP | FN | FP | TN | Precision YES | Recall YES | Specificity | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Grouped (primary)** | **552** | **332** | **672** | **4,562** | **0.451** | **0.624** | **0.872** | 0.836 |
| Stratified | 540 | 344 | 540 | 4,694 | 0.500 | 0.611 | 0.897 | 0.856 |
| standard, grouped (for comparison) | 444 | 440 | 521 | 4,713 | 0.460 | 0.502 | 0.900 | 0.843 |

On unseen videos the detector finds 552 of 884 code-switched comments, but 672 of its 1,224 YES predictions are false positives. Accuracy is *lower* than with standard preprocessing (0.836 vs 0.843). The improvement is in minority-class recall, which macro-F1 rewards.

![Confusion matrices](../results/figures/final_confusion_matrices.png)

### 5.3 Density groups (grouped CV; 95% bootstrap CI of the change)

| Group (n) | standard | csaware_full | Change |
|---|---:|---:|---:|
| MONO (5,234), specificity | 0.900 | 0.872 | −0.029 [−0.038, −0.020] |
| CS-LOW (306), recall | 0.546 | 0.690 | +0.144 [+0.092, +0.196] |
| CS-MEDIUM (288), recall | 0.493 | 0.594 | +0.101 [+0.038, +0.160] |
| CS-HIGH (290), recall | 0.466 | 0.586 | +0.121 [+0.069, +0.172] |

Recall improves significantly in every density group, but the gain does not grow with density.

![Density groups](../results/figures/final_density_group_performance.png)

### 5.4 Comment length (grouped CV)

The false-negative rate is highest for comments of 4–12 words (0.444–0.472) and lowest above 25 words (0.213). The false-positive rate climbs steadily with length, from 0.047 (1–3 words) to 0.324 (>25 words). Long monolingual comments contain more tokens the tagger can mislabel.

![Errors by length](../results/figures/final_error_rate_by_length.png)

## 6. Hypotheses

| | Result (grouped CV, primary) | Verdict |
|---|---|---|
| H1 csaware_full > standard | Δ macro-F1 +0.018 [+0.003, +0.034], p_Holm = 0.034; stratified +0.036 [+0.021, +0.052]; 4/5 and 5/5 folds | **Supported** (macro-F1; not accuracy) |
| H2 csaware_text > standard | Δ −0.004 [−0.014, +0.006], p_Holm = 0.418; stratified +0.004 [−0.005, +0.014] | **Not supported** |
| H3 gain larger for MEDIUM/HIGH than LOW | MEDIUM − LOW −0.043 [−0.124, +0.037]; HIGH − LOW −0.023 [−0.095, +0.053] | **Not supported** |
| C1 cost on MONO specificity | −0.029 [−0.038, −0.020]; stratified −0.016 [−0.025, −0.008] | **Cost confirmed** |

Details are in [hypothesis_evaluation.md](hypothesis_evaluation.md).

## 7. Error analysis

The full analysis is in [error_analysis.md](error_analysis.md); `results/error_catalog.csv` holds 1,004 rows. The final detector under grouped CV makes 1,004 errors:

- **672 false positives**, two-thirds of all errors.
- **332 false negatives:** 95 in LOW, 117 in MEDIUM and 120 in HIGH.

Main patterns (`results/error_breakdown.csv`):

- **Monolingual Russian comments are flagged about 2.6 times as often as monolingual Kazakh ones** (false-positive rate 0.236 vs 0.090).
- **79% of false positives (529 of 672) are comments where the tagger found both K and R tokens.** These are tagger errors that the classifier trusts.
- **Missed switches follow tagger misses.** When the tagger finds no Kazakh token in a code-switched comment, 59 of 69 are missed (0.855). When it finds no Russian token, 82 of 140 are missed (0.586).
- **Errors concentrate where the annotation is less certain.** The false-negative rate is 0.495 for MEDIUM-confidence and 0.458 for LOW-confidence annotations, against 0.210 for HIGH.

No linguistic error category is assigned yet. Categories are filled only from manually verified coding, for which the pipeline has created a private template.

## 8. Inconsistencies found and resolved

`results/historical/consistency_checks.csv` holds the list for the stored results.

1. **Weeks 7–8 report:** "Same ordering under grouped CV" does not hold. csaware_text (0.690) is below standard (0.694).
2. **Weeks 7–8 report:** the gain is described as "largest on MEDIUM/HIGH". The rerun's grouped-CV gains are LOW +0.144, MEDIUM +0.101 and HIGH +0.121, and the differences are not significant (H3).
3. **Weeks 7–8 report:** the MONO specificity cost of 1.5 points is correct for stratified CV only. Under grouped CV it is about 3 points.
4. **Weeks 7–8 report:** short comments are described as the main difficulty. False negatives peak at 4–12 words, and very short comments (1–3 words) have the lowest false-positive rate.
5. **Notebook 03 conclusions:** "the ordering of methods is the same … across representations and models" holds for csaware_full vs standard (12/12) but not for csaware_text vs standard (6/12).
6. **Notebook 03** read `results_*.csv` from the private data folder. This is fixed.
7. **Notebook 02** used its own settings (C=1, default `min_df`, cross-fitted training tags). Its numbers are a separate protocol and are not mixed with these results.
8. **`results_by_group.csv`:** the per-group `macro_f1` and `precision_YES` columns are degenerate in single-class groups. Only accuracy is meaningful there.
9. **Partner repository:** it calls 0.711 the score of "Dilnaz's trained detector". 0.711 was a CV estimate, and no model file existed until this sprint. The grouped-CV estimate for the saved detector is 0.712.
10. **csaware_full scores** differ from the stored table by up to 0.0023 (precision YES; at most 0.0019 in macro-F1) for numerical reasons (§4). The stored table is kept unchanged as the historical record.

No separate manuscript exists in either repository. The README, the Weeks 7–8 report, the notebooks and the partner's report were compared instead.

## 9. Final detector and integration

- **Model:** csaware_full + TF-IDF word+char + logistic regression (C=10, balanced), trained on all 6,118 comments. It is saved as `models/cs_detector.joblib` (1.1 MB) with `models/model_card.json`, which records the data hash, the CV estimates for both schemes and the library versions. The file holds scikit-learn objects only, and the n-grams pruned by `min_df` are removed. It is committed after a vocabulary check: no e-mail addresses, phone numbers or usernames, but it does include public names such as channel or celebrity names (`models/README.md`).
- **CLI:** `python src/predict_cs.py "comment" [--explain]`.
- **Sentiment project:** `src/sentiment_adapter.annotate()` is a drop-in for the heuristic `annotate` and adds a probability and the method name. `integration/sentiment_repo.patch` connects it to the partner repository.

  In a local copy with the patch applied, the partner's `python -m src combined-report` grouped its 245-comment sentiment holdout by the detector into 141 NO and 104 YES comments. Sentiment macro-F1 was 0.639 and 0.538 respectively (`results/sentiment_integration_check.json`). These are *predicted* code-switch groups on a corpus the detector was not validated on, so the result is exploratory.

## 10. Limitations

- The labels are not fully human-verified, and agreement is unmeasured. Errors are concentrated in lower-confidence annotations, so part of the measured error may be label noise.
- Single seed, untuned linear models, no transformer baseline. The final configuration was chosen from results on the same folds, so its estimate is slightly optimistic.
- YES precision is 0.45 on unseen videos. Use the detector for screening and analysis, not as ground truth.
- The tagger is weak (Spearman 0.355 with annotated switches). Latin-script Kazakh and Russian is tagged L, not transliterated. Russian monolingual comments are over-flagged.
- About 300 comments per density group allow only differences larger than about 0.08 to be detected.
- 37 videos from 17 channels, selected genres only.

## 11. Conclusion

Explicit word-level language-tag features improve Kazakh–Russian code-switch detection over standard preprocessing, and the effect holds on unseen videos, although it is small there (+0.018 macro-F1). The gain comes from recall on code-switched comments at every density level, and it is paid for with more false positives on monolingual, especially Russian, comments. Orthographic normalisation alone gives nothing. The next improvements should target the tagger: diacritic-free Kazakh, Russian words mis-tagged as Kazakh, and transliteration. The project now has a reproducible pipeline, a saved detector, a CLI and a tested bridge to the sentiment study.

## Reproduce

```bash
python src/final_pipeline.py --data data/private/df_with_density.csv --full-grid   # about 10 minutes on CPU
python src/check_consistency.py && python -m pytest -q
```
