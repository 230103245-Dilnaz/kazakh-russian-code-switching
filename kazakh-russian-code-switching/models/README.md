# Models

`cs_detector.joblib` (the trained code-switch detector) and `model_card.json` are written here by:

```bash
python src/final_pipeline.py --data data/private/df_with_density.csv
```

**Current status:** the model was trained on 7 December 2026 on all 6,118 comments (1.1 MB; data SHA-256 `7e77da34…`). Both `cs_detector.joblib` and `model_card.json` are committed. The file was published after the vocabulary check below. Cross-validated estimates (grouped CV): macro-F1 0.712, precision YES 0.451, recall YES 0.624, specificity 0.872.

## What the file contains

- A plain dictionary of scikit-learn objects (word, character and tag TF-IDF vectorisers, scaler, logistic regression, Naive Bayes tagger) plus the tagger lexicon and metadata. It holds no custom Python classes, so it loads from this repository and from a copy of `src/` in the sentiment project.
- Configuration: csaware_full + TF-IDF word (1–2) + char_wb (2–5) + logistic regression (C=10, balanced), trained on all 6,118 comments. Decision threshold: P(YES) ≥ 0.5.
- `model_card.json` records the training-data SHA-256, class counts, the out-of-fold estimates for both CV schemes, and the Python, numpy and scikit-learn versions. Load the model with the same scikit-learn version.

## Privacy review (done before publishing)

The vectorisers store the vocabulary learned from the comments: word uni/bigrams and character n-grams that occur in at least two comments, plus the tagger lexicon. The pipeline deletes the n-grams pruned by `min_df`, which would otherwise keep fragments of single comments. Names or rare phrases repeated across comments can still be present. `.gitignore` therefore excludes `*.joblib` by default, and this file was added explicitly.

Checked on 7 December 2026: 12,830 word n-grams, 48,844 character n-grams and 5,556 lexicon entries. No phone-number-like digit strings, e-mail addresses or @usernames were found (they are replaced by placeholders during cleaning). Public names such as channel or celebrity names are present. The owner chose to publish the file. If the model is retrained, repeat the check and add the file with `git add -f models/cs_detector.joblib`.

## Usage

```bash
python src/predict_cs.py "Рахмет, очень красиво получилось" --explain
```

```python
from sentiment_adapter import annotate      # or: from partner.src.sentiment_adapter import annotate
annotate("comment text")  # {'code_switch': 'YES'|'NO', 'annotation_confidence', 'code_switch_probability', ...}
```
