# Error analysis

## What exists now and what is pending

| Output | Status |
|---|---|
| Error counts by type and density group, for all 48 stored configurations | **Done**, derived exactly from stored results: `results/historical/group_counts.csv` |
| Confusion matrices | **Done**: `results/historical/derived_confusion_matrices.csv`, `results/figures/hist_confusion_matrices.png` |
| Row-level error catalog `results/error_catalog.csv` | **Schema only.** Rows require the private annotated file; the pipeline writes them |
| Linguistic error categories | **None assigned.** Categories are filled only after a person reads the comment and marks the row verified |

No error example, comment text or category has been invented. The qualitative patterns in the Weeks 7–8 report and notebook 02 (short comments, Latin-script tokens, Kazakh written without Kazakh letters) are treated below as hypotheses for the coding pass, not as measured prevalences.

## Aggregate errors (final configuration: csaware_full, LR, word+char)

| Group | n | Grouped CV errors | Rate | Stratified CV errors | Rate |
|---|---:|---:|---:|---:|---:|
| MONO, false positives | 5,234 | 676 | 0.129 | 535 | 0.102 |
| CS-LOW, false negatives | 306 | 96 | 0.314 | 108 | 0.353 |
| CS-MEDIUM, false negatives | 288 | 118 | 0.410 | 120 | 0.417 |
| CS-HIGH, false negatives | 290 | 119 | 0.410 | 116 | 0.400 |
| **Total** | 6,118 | **1,009** | | **879** | |

The rates are 1 − specificity for MONO and 1 − recall for the CS groups (from `group_counts.csv`).

Observations:

- **False positives are the larger error mass.** Under grouped CV, 676 of 1,009 errors (67%) are monolingual comments predicted as code-switched. The cost check C1 shows that the language-tag features add 155 of them compared with standard preprocessing. Likely sources, to be verified in the coding pass, are Russian loanwords inside Kazakh text and shared words. These are the same cases behind the 8 NO comments with MEDIUM/HIGH annotated density.
- **Dense mixing is missed more often than sparse mixing.** About 41% of MEDIUM and HIGH code-switched comments are missed, against 31–35% for LOW. The Weeks 7–8 report attributes this to length: dense comments are short (median 5–10 words), which leaves few tokens to tag. The rerun measures this directly with `results/final_length_metrics.csv` and `final_error_rate_by_length.png`.
- **The grouped-CV error increase is mostly false positives** (535 → 676), while false negatives barely change (344 → 333). Moving to unseen videos mainly makes MONO comments from new channels look mixed. This fits a lexicon learned from other channels' vocabulary.

## Row-level catalog: columns

`results/error_catalog.csv` is public and contains no text and no YouTube IDs.

| Column | Meaning |
|---|---|
| `item_id` | 12-character SHA-256 prefix of the comment ID (joins to the private file) |
| `scheme`, `fold` | CV scheme (grouped = primary) and test fold |
| `reference_label`, `predicted_label` | YES / NO |
| `error_type` | `false_positive` (reference NO) or `false_negative` (reference YES) |
| `p_yes` | out-of-fold probability of YES |
| `eval_group`, `density_group` | MONO / CS-LOW / CS-MEDIUM / CS-HIGH and the annotated density group |
| `annotated_num_switches`, `cs_density` | annotated switches and switches ÷ words |
| `comment_length_words`, `length_bin` | words in the comment; 1–3, 4–6, 7–12, 13–25, >25 |
| `annotation_confidence`, `final_language_label` | from the annotation |
| `auto_pattern` | **automatic** surface pattern from the fold's own tagger (very short; has a Latin-script token; no Kazakh-tagged token; no Russian-tagged token; both tagged). Descriptive only; not a linguistic judgement |
| `linguistic_error_category` | filled **only** from verified manual coding |
| `category_verified` | True only for manually verified rows |

The private companion `data/private/error_catalog_with_text.csv` adds the comment text for coding. It never leaves `data/private/`.

## Manual coding procedure

1. Run the pipeline. It creates `data/private/error_categories_manual.csv` with one row per error and the text.
2. For each row, read the comment and choose **one** category from the list below. Set `verified` to `yes`, and use initials or a role in `coder` (no student IDs). Notes stay private.
3. Coding all 1,009 grouped-CV errors is the target. If time is short, code a random sample stratified by `error_type` × `eval_group` and record the sample size. Prevalences then apply only to that sample.
4. Rerun the pipeline. Verified categories are merged into `results/error_catalog.csv`, and `final_metrics.json` reports how many were merged.
5. If a second person codes an overlapping subset, report Cohen's kappa for the categories. Otherwise, state that category agreement is unmeasured.

### Categories

| Category | Use when |
|---|---|
| `LOANWORD_OR_SHARED_WORD` | the "switch" is an established loan or a word shared by both languages (телефон, класс, видео) |
| `DIACRITIC_FREE_KAZAKH` | Kazakh written without Kazakh-specific letters, so it is tagged as Russian or unknown |
| `LATIN_SCRIPT` | Kazakh or Russian written in Latin script, or English tokens |
| `PROPER_NOUN` | names of people, places or channels drive the error |
| `VERY_SHORT` | 1–3 words; not enough context |
| `SINGLE_INSERTION` | one inserted word or discourse marker (рахмет, спасибо, жаным) |
| `INTRA_WORD_MIXING` | a Kazakh suffix on a Russian stem or the reverse (видеоны, блогерлер) |
| `OTHER_LANGUAGE` | Kyrgyz, Uzbek, Ukrainian or English material confuses the tagger |
| `ANNOTATION_ERROR` | the reference label itself looks wrong under the guideline |
| `OTHER` | none of the above; describe in notes |

The words in brackets illustrate the category definitions. They are not examples taken from the corpus.
