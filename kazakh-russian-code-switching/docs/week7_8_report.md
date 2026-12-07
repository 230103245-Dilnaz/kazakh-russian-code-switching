> **Week 15 review note.** The numbers in this report match the stored result tables. Two statements do not: the method ordering under grouped CV is not the same (csaware_text 0.690 < standard 0.694), and the gain is not largest for MEDIUM density (MEDIUM gains least). See `docs/final_report.md` §7. The text below is kept unchanged as the historical Weeks 7–8 record.

# Weeks 7-8: Preprocessing and Evaluation Framework

## 1. Dataset for subgroup analysis
- Source: `df_with_density.csv` (6,982 comments, 37 videos).
- Task: binary code-switch detection, target `final_code_switch` (YES/NO).
- Removed: 864 comments with label UNCLEAR → **6,118 comments** (NO 5,234 / YES 884).
- Evaluation groups: **MONO** (NO, 5,234), **CS-LOW** (306), **CS-MEDIUM** (288), **CS-HIGH** (290).
  Density comes from `density_group` (annotated switches / words). NaN density occurs only for comments with 0 switches, so those are MONO.

## 2. Preprocessing methods
| Method | Description |
|---|---|
| raw | `comment_text_clean` as is (no lowercasing) |
| standard | lowercase, remove placeholders and punctuation, whitespace/regex tokens |
| csaware_text | Unicode NFKC, keep placeholders as `<URL>`/`<MENTION>`, squash repeated letters, fix Latin homoglyphs inside Cyrillic words, fold Kazakh letters (қ→к, ә→а, ү→у ...) to unify informal spelling |
| csaware_full | csaware_text + word-level language tags (K/R/L/U/N), tag-sequence n-grams, numeric features (share of K/R/L tokens, number of switches, switch rate) |

The word-level tagger uses a hard rule (Kazakh-only letter → K), a log-odds lexicon learned from KAZ/RUS comments, and a char-n-gram Naive Bayes for unseen words. It is **re-fit inside every training fold** (no leakage).

## 3. Evaluation framework
- 5-fold CV, seed 42, saved in `folds.csv`.
  - `stratified`: stratified by class × density group.
  - `grouped`: StratifiedGroupKFold, all comments of a video stay in one fold (stricter).
- Representations: TF-IDF word (1-2), char_wb (2-5), word+char. Models: Logistic Regression, Linear SVM (class_weight=balanced, C fixed, not tuned).
- Metrics: macro-F1 (mean ± std over folds); accuracy per group on pooled out-of-fold predictions (recall for CS groups, specificity for MONO).

## 4. Preliminary results (LR, word+char, stratified CV)
| Preprocessing | Macro-F1 | MONO | CS-LOW | CS-MEDIUM | CS-HIGH |
|---|---|---|---|---|---|
| raw | 0.689 | 0.917 | 0.520 | 0.420 | 0.417 |
| standard | 0.696 | 0.913 | 0.526 | 0.469 | 0.434 |
| csaware_text | 0.700 | 0.912 | 0.533 | 0.476 | 0.459 |
| **csaware_full** | **0.733** | 0.898 | **0.647** | **0.583** | **0.600** |

Same ordering under grouped CV (csaware_full 0.711 vs standard 0.694).

Observations (preliminary, to be confirmed in weeks 9-10):
- Normalisation alone (csaware_text) gives only a small gain over standard, within about one fold-std.
- The gain comes mainly from language-tag features, and it is largest on MEDIUM/HIGH density groups, at the cost of about 1.5 points of specificity on MONO.
- Medium/high-density comments are short (median 5-10 words) and the baseline misses more than half of them.

## 5. Limitations
- Density groups are imbalanced; MEDIUM and HIGH have about 290 comments each.
- Annotation inconsistencies: 19 YES comments have `final_num_switches = 0`; 8 NO comments have MEDIUM/HIGH density (Kazakh text with Russian loanwords).
- The language tagger is crude: Spearman correlation between predicted and annotated switch counts is only 0.36. Latin-script Kazakh/Russian transliteration is tagged "L" rather than converted.
- Single seed, untuned hyperparameters, no transformer model yet.
