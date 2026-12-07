# Error analysis

This analysis covers the final detector (csaware_full, LR, word+char) with out-of-fold predictions under **video-grouped CV**, on all 6,118 comments.

Sources:

- `results/error_catalog.csv`: one row per error, 1,004 rows, no text.
- `results/error_breakdown.csv`: error rates by attribute, for both schemes.
- `results/final_length_metrics.csv`.

## Overview

| Reference group | n | Errors | Error type | Error rate |
|---|---:|---:|---|---:|
| MONO | 5,234 | 672 | false positive | 0.128 |
| CS-LOW | 306 | 95 | false negative | 0.310 |
| CS-MEDIUM | 288 | 117 | false negative | 0.406 |
| CS-HIGH | 290 | 120 | false negative | 0.414 |
| **Total** | 6,118 | **1,004** | | |

Two-thirds of the errors are false positives. The detector's precision on YES is 0.451.

## Patterns

All rates below are measured under grouped CV, from `error_breakdown.csv`.

**1. Russian monolingual comments are over-flagged.** Among NO comments, the false-positive rate is 0.236 for Russian (330 of 1,400) and 0.090 for Kazakh (340 of 3,791). A likely explanation, to be checked in the manual coding: the Kazakh-letter rule anchors Kazakh tokens, while Russian has no equivalent marker, so Russian words more often receive spurious K tags from the lexicon and the character model. Diacritic-free Kazakh in the training data may teach the tagger that some Russian-looking forms are Kazakh.

**2. False positives are tagger errors the classifier trusts.** In 529 of 672 false positives (79%), the fold's tagger marked both K and R tokens. Comments of that pattern have a false-positive rate of 0.390, against 0.014 when no Russian token is tagged.

**3. Missed switches follow missed tags.** For code-switched comments:

| Fold tagger output | YES comments | Missed | Rate |
|---|---:|---:|---:|
| no Kazakh-tagged token | 69 | 59 | 0.855 |
| no Russian-tagged token | 140 | 82 | 0.586 |
| 1–3 words | 77 | 30 | 0.390 |
| has a Latin-script token | 31 | 8 | 0.258 |
| both languages tagged | 567 | 153 | 0.270 |

When the tagger sees only one language, the detector rarely says YES. Better token-level tagging (diacritic-free Kazakh, Russian stems with Kazakh suffixes, transliteration) is the most direct route to higher recall.

**4. Length works in opposite directions** (`final_error_rate_by_length.png`):

| Words | False-negative rate (YES n) | False-positive rate (NO n) |
|---|---:|---:|
| 1–3 | 0.390 (77) | 0.047 (1,153) |
| 4–6 | 0.444 (180) | 0.094 (1,394) |
| 7–12 | 0.472 (282) | 0.137 (1,392) |
| 13–25 | 0.328 (134) | 0.178 (847) |
| >25 | 0.213 (211) | 0.324 (448) |

Medium-length comments are missed most often. Long comments are rarely missed but often falsely flagged, because one mis-tagged token is enough. This corrects the earlier assumption that very short comments are the main problem.

**5. Errors concentrate in uncertain annotations.** The false-negative rate is 0.210 for HIGH-confidence annotations, 0.495 for MEDIUM and 0.458 for LOW. The false-positive rate is 0.103 for HIGH and 0.189 for MEDIUM. Some of these "errors" may be label noise: the labels come from heuristic pre-annotation. The known inconsistencies are 19 YES comments with 0 switches and 8 NO comments with MEDIUM/HIGH density.

**6. Density.** MEDIUM and HIGH code-switched comments are missed more often than LOW ones (0.406 and 0.414 vs 0.310). Per the annotation, LOW comments are long and contain more switches in absolute terms: an average of 3.4 annotated switches, against 1.8 for HIGH (`results/reproduction/rerun_lid_validation_by_group.csv`). They give the tagger more chances.

## Row-level catalog

`results/error_catalog.csv` is public. It contains no comment text and no YouTube IDs.

| Column | Meaning |
|---|---|
| `item_id` | 12-character SHA-256 prefix of the comment ID (joins to the private file) |
| `scheme`, `fold` | grouped CV and its test fold |
| `reference_label`, `predicted_label` | YES / NO |
| `error_type` | `false_positive` (reference NO) or `false_negative` (reference YES) |
| `p_yes` | out-of-fold probability of YES (false positives: median 0.76; false negatives: median 0.23) |
| `eval_group`, `density_group` | MONO / CS-LOW / CS-MEDIUM / CS-HIGH and the annotated density group |
| `annotated_num_switches`, `cs_density` | annotated switches; annotated `code_switch_density` as a proportion of words |
| `comment_length_words`, `length_bin` | word count; 1–3, 4–6, 7–12, 13–25, >25 |
| `annotation_confidence`, `final_language_label` | from the annotation |
| `auto_pattern` | **automatic** surface pattern from the fold's own tagger. Descriptive only; not a linguistic judgement |
| `linguistic_error_category` | filled **only** from verified manual coding (currently empty) |
| `category_verified` | True only for manually verified rows (currently none) |

The private companion `data/private/error_catalog_with_text.csv` adds the comment text for coding. Like everything in `data/private/`, it is ignored by Git.

## Manual coding (pending, owner)

The linguistic category is a human judgement, so it was not filled automatically.

1. Open `data/private/error_categories_manual.csv`, created by the pipeline with all 1,004 errors and their text.
2. For each row, choose one category from the list below. Set `verified` to `yes`, and use initials or a role in `coder` (no student IDs). Notes stay private.
3. If coding all rows is not feasible, code a random sample stratified by `error_type` × `eval_group` (for example 100 false positives and 100 false negatives) and report the sample size. Prevalences then apply only to that sample.
4. Rerun `python src/final_pipeline.py --data data/private/df_with_density.csv`. Verified categories are merged into `results/error_catalog.csv`, and `final_metrics.json` reports how many were merged.
5. If a second person codes an overlapping subset, report Cohen's kappa for the categories. Otherwise, state that agreement is unmeasured.

### Categories

| Category | Use when |
|---|---|
| `LOANWORD_OR_SHARED_WORD` | the "switch" is an established loan or a shared word (телефон, класс, видео) |
| `DIACRITIC_FREE_KAZAKH` | Kazakh written without Kazakh-specific letters and tagged as Russian or unknown |
| `LATIN_SCRIPT` | Kazakh or Russian in Latin script, or English tokens |
| `PROPER_NOUN` | names of people, places or channels drive the error |
| `VERY_SHORT` | 1–3 words; not enough context |
| `SINGLE_INSERTION` | one inserted word or discourse marker (рахмет, спасибо, жаным) |
| `INTRA_WORD_MIXING` | a Kazakh suffix on a Russian stem or the reverse (видеоны, блогерлер) |
| `OTHER_LANGUAGE` | Kyrgyz, Uzbek, Ukrainian or English material confuses the tagger |
| `ANNOTATION_ERROR` | the reference label itself looks wrong under the guideline |
| `OTHER` | none of the above; describe in notes |

The words in brackets illustrate the definitions. They are not examples taken from the corpus.
