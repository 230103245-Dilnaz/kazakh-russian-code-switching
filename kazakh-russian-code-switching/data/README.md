# Data directory

- `sampling/`: public video-level metadata for the 37 sampled videos and the search queries. This is the only data tracked in Git.
- `private/`: local-only inputs and text-bearing outputs, ignored by Git (`.gitignore`). Expected files:
  - `df_with_density.csv`: the annotated comments (required by `src/final_pipeline.py`)
  - `folds.csv`: the original seed-42 folds (optional; checked against the regenerated folds)
  - `comments_raw.jsonl`: the raw collection (cleaning notebook only)
  - created by the pipeline: `error_catalog_with_text.csv`, `error_categories_manual.csv`, `reproduction_grid/`

Instead of `private/`, you can set `CS_DATA_DIR` for the notebooks or pass `--data` to the pipeline. Required columns are listed in `docs/dataset_card.md`.
