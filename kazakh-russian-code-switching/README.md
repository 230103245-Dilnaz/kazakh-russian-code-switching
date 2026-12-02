# Kazakh–Russian Code-Switching in YouTube Comments

Research project on binary code-switch detection in informal bilingual YouTube comments. It compares raw, standard, code-switch-aware text normalization, and language-tag-based feature extraction using TF-IDF, Logistic Regression and Linear SVM.

## Dataset

- 7,483 collected comments; 6,982 after cleaning; 6,118 usable for binary classification (5,234 NO and 884 YES).
- 37 sampled videos in the source dataset.
- Five-fold stratified and video-grouped cross-validation (seed 42).
- Heuristic pre-annotation is not a fully human-verified gold standard.

## Preliminary results

| Preprocessing | Stratified macro-F1 (LR word+char) |
|---|---:|
| raw | 0.689 |
| standard | 0.696 |
| csaware_text | 0.700 |
| csaware_full | 0.733 |

Grouped CV: 0.711 for csaware_full vs 0.694 for standard. These are supplied historical results, not a new run. See [report](docs/week7_8_report.md) for limitations.

![Macro-F1](results/figures/fig_macro_f1.png)

![Group accuracy](results/figures/fig_group_accuracy.png)

## Structure

- `src/`: collection, heuristic annotation and preprocessing modules.
- `notebooks/`: cleaning, corpus analysis and experimental analysis.
- `data/sampling/`: final video selection and search queries.
- `data/private/`: local-only datasets and folds (not tracked).
- `results/`: aggregate CSV metrics and figures.
- `docs/`: research report.
- `archive/`: local-only historical materials.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell activation: `.venv\Scripts\Activate.ps1`. Set `YOUTUBE_API_KEY` and a private random `ANON_SALT` in the shell before collecting comments. The example environment file is documentation only; scripts do not automatically load it. Never commit secrets.

```bash
python src/dataparser.py --help
python src/heuristic_annotate.py --help
cd notebooks
jupyter lab
```

Open notebooks from the `notebooks/` directory. The cleaning notebook requires the local raw JSONL. The corpus analysis notebook requires `df_with_density.csv`, `folds.csv` and aggregate results. The experimental analysis notebook imports `src/evaluation.py`. Place the required private CSV inputs in `data/private/`, or set `CS_DATA_DIR` to their local directory, before running it. Saved results remain available independently.

## Reproducibility and limitations

Notebook outputs were cleared for privacy; paths were adjusted for this repository. Full experiments were not rerun. Dependencies are unpinned because original environment versions were not supplied. Do not train on precomputed full-dataset language-tag features without checking leakage; fit learned preprocessing within training folds. The original annotation and density inconsistencies are documented in the report. No data redistribution permission or license is assumed.
