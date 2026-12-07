# Dataset card: Kazakh–Russian code-switching in YouTube comments

## Summary

| Item | Value |
|---|---|
| Task | Binary detection of Kazakh–Russian code-switching in a comment (`final_code_switch`: YES / NO) |
| Source | Public YouTube comments, collected through the YouTube Data API v3 on 2026-09-26 |
| Videos / channels | 37 videos from 17 channels (`data/sampling/videos_sampled_final.jsonl`) |
| Collected | 7,483 comments |
| After cleaning (annotated file) | 6,982 comments |
| Removed as UNCLEAR | 864 |
| Modelling set | **6,118** comments: **884 YES** (14.4%), **5,234 NO** |
| Density groups (YES only) | CS-LOW 306, CS-MEDIUM 288, CS-HIGH 290 |
| Folds | 5-fold, seed 42: stratified (class × density) and video-grouped (StratifiedGroupKFold) |
| Public in this repository | Video-level sampling metadata and search queries only |
| Private (not in Git) | Raw comments, annotated comments, folds, text-bearing outputs |

The counts come from the project README and the Weeks 7–8 report. The stored result tables confirm the modelling-set counts (6,118, 884, 5,234 and the three group sizes): see `results/historical/summary.json`. The counts of 7,483 and 6,982 can be checked only with the private files.

## Sampling

Videos were found with Kazakh and Russian search queries (`data/sampling/vlog_queries.txt` and the defaults in `src/dataparser.py`). The research categories are vlog/lifestyle (10 videos), stand-up comedy (8), entertainment (7), podcast/interview (7), expert/educational (3) and other (2). Publication dates range from 2017-08-08 to 2026-09-24. The selection targets genres where bilingual commenting is common, so the corpus is **not** a random sample of Kazakh YouTube.

## Collection and anonymisation (`src/dataparser.py`)

- Top-level comments and replies are collected per video, with video metadata.
- Author names are never saved. An author is represented by `author_hash`: the first 16 hex characters of SHA-256(salt + author channel ID), with the display name used only if the channel ID is missing. **The code falls back to a placeholder salt if `ANON_SALT` is not set.** Always set a private random salt, otherwise the hashes are weak.
- The API key is read from `YOUTUBE_API_KEY` in the environment. No key is stored in the repository.

## Cleaning (`notebooks/01_data_cleaning.ipynb`)

1. Drop duplicate comment IDs.
2. Replace e-mail addresses, phone numbers, URLs and @mentions with `[EMAIL]`, `[PHONE]`, `[URL]` and `[MENTION]`.
3. Remove emoji from the NLP text (`comment_text_clean`); an emoji count is computed for inspection.
4. Drop empty and emoji-only comments. Flag possible spam and long character repeats for manual review.

## Annotation

The fields are `language_label`, `switch_direction`, `code_switch`, `dominant_language`, `num_switches` and `annotation_confidence`. The final versions used for modelling are `final_code_switch`, `final_language_label`, `final_switch_direction` and `final_num_switches`.

- **Pre-annotation:** `src/heuristic_annotate.py` classifies words using Kazakh-specific letters, stop-word lists and suffixes, then counts switches. It treats a single minority-language word in a ≥85% majority as a loanword rather than a switch.
- **Final labels:** the project states that the labels are **not a fully human-verified gold standard**. The share of rows checked by hand and the annotator protocol are not documented in the repository. **Inter-annotator agreement was not measured, and no agreement score exists.**
- **Density:** density = annotated switches ÷ words. YES comments are grouped as LOW, MEDIUM or HIGH (`density_group`). A missing density occurs only for comments without switches, which form MONO.
- **Known inconsistencies** (Weeks 7–8 report): 19 YES comments have `final_num_switches = 0`; 8 NO comments have MEDIUM or HIGH density, typically Kazakh text with Russian loanwords. They are kept as labelled. The final pipeline reports both counts in `results/final_metrics.json`.

## Modelling preprocessing (`src/preprocessing.py`)

| Variant | Steps | Learned from data? |
|---|---|---|
| raw | none | no |
| standard | remove placeholders → lowercase → `\w+` tokens | no |
| csaware_text | NFKC → placeholders as `<URL>` etc. → lowercase → squash ≥3 repeats → repair Latin homoglyphs inside Cyrillic words → fold Kazakh letters (ә→а, ғ→г, қ→к, ң→н, ө→о, ұ/ү→у, һ→х, і→и, ё→е) | no |
| csaware_full | csaware_text + per-token tags K/R/L/U/N + tag n-grams + 9 numeric features (token shares, K/R/L switches, switch rate, both-languages flag) | **yes**: the tagger lexicon and Naive Bayes model are fitted on the training fold's KAZ/RUS comments |

Tagging uses the unfolded token (so Kazakh letters still signal Kazakh), and the folded token is used as model text.

## Files expected in `data/private/` (not in Git)

| File | Needed for | Required columns |
|---|---|---|
| `df_with_density.csv` | everything comment-level | `comment_id`, `video_id`, `comment_text_clean`, `final_code_switch`, `final_language_label`, `density_group`; recommended: `final_num_switches`, `word_count`, `annotation_confidence`, `channel_name` |
| `folds.csv` | checking the original folds | `comment_id`, `fold_stratified`, `fold_grouped` (`evaluation.py` regenerates them identically) |
| `comments_raw.jsonl` | the cleaning notebook only | raw API export |
| `error_categories_manual.csv` | manual error coding | created by the pipeline as a template |

## Intended use and limits

The data supports research on code-switch detection and on how mixing interacts with other NLP tasks, such as the partner's sentiment study. It is not suitable for identifying or profiling individual commenters. No licence or redistribution permission for the comment text is assumed, so comment-level data stays private. The corpus covers 37 videos and a few genres; topic and channel effects are confounded with code-switching rates.

## Ethics and privacy

- No comment text, comment ID, author hash or annotation is published.
- Public result files use 12-character pseudonymous item IDs (a SHA-256 prefix of the comment ID) and no text.
- A trained model stores vocabulary learned from the comments. The model file is ignored by Git by default; see `models/README.md` before publishing it.
