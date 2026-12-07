# Models

`cs_detector.joblib` (the trained code-switch detector) and `model_card.json` are written here by:

```bash
python src/final_pipeline.py --data data/private/df_with_density.csv
```

**Current status:** the model was trained on 7 December 2026 on all 6,118 comments (1.1 MB; data SHA-256 `7e77da34…`). `model_card.json` is committed. `cs_detector.joblib` is ignored by Git until you decide to publish it (see below). Cross-validated estimates (grouped CV): macro-F1 0.712, precision YES 0.451, recall YES 0.624, specificity 0.872.

## What the file contains

- A plain dictionary of scikit-learn objects (word, character and tag TF-IDF vectorisers, scaler, logistic regression, Naive Bayes tagger) plus the tagger lexicon and metadata. It holds no custom Python classes, so it loads from this repository and from a copy of `src/` in the sentiment project.
- Configuration: csaware_full + TF-IDF word (1–2) + char_wb (2–5) + logistic regression (C=10, balanced), trained on all 6,118 comments. Decision threshold: P(YES) ≥ 0.5.
- `model_card.json` records the training-data SHA-256, class counts, the out-of-fold estimates for both CV schemes, and the Python, numpy and scikit-learn versions. Load the model with the same scikit-learn version.

## Privacy review before committing the model

The vectorisers store the vocabulary learned from the comments: word uni/bigrams and character n-grams that occur in at least two comments, plus the tagger lexicon. The pipeline deletes the n-grams pruned by `min_df`, which would otherwise keep fragments of single comments. Names or rare phrases repeated across comments can still be present. `.gitignore` therefore excludes `*.joblib`. To publish the model:

1. Inspect the vocabulary, for example with `CodeSwitchDetector.load(p).word_vec_.vocabulary_`, for names or identifying phrases.
2. If acceptable, run `git add -f models/cs_detector.joblib`. Otherwise share the file privately with the sentiment project.

## Usage

```bash
python src/predict_cs.py "Рахмет, очень красиво получилось" --explain
```

```python
from sentiment_adapter import annotate      # or: from partner.src.sentiment_adapter import annotate
annotate("comment text")  # {'code_switch': 'YES'|'NO', 'annotation_confidence', 'code_switch_probability', ...}
```
