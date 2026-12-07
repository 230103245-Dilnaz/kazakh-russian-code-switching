# Hypothesis evaluation

## Where the hypotheses come from

The project's research question appears in notebook 03 and in the shared research framing of the sentiment repository. It asks whether preprocessing that respects Kazakh letters and adds word-level language tags helps a linear classifier detect code-switching, especially in short, heavily mixed comments, and whether the effect differs by code-switch density. The Weeks 7–8 report gave preliminary observations "to be confirmed in weeks 9–10". The hypotheses below restate that question in testable form. The labels H1–H3 and C1 are introduced here; the statements are not new claims.

| ID | Statement |
|---|---|
| H1 | Code-switch-aware preprocessing with language-tag features (csaware_full) gives higher macro-F1 than standard preprocessing. |
| H2 | Code-switch-aware text normalisation alone (csaware_text) gives higher macro-F1 than standard preprocessing. |
| H3 | The recall gain of csaware_full over standard is larger for MEDIUM and HIGH density comments than for LOW density comments. |
| C1 | Cost check: csaware_full lowers specificity on monolingual (MONO) comments. |

Reference configuration: LR + TF-IDF word+char. **Primary protocol: video-grouped CV**; stratified CV is secondary.

## Decision rules (fixed before the comment-level run; `src/final_pipeline.py::decide`)

- **H1, H2: supported** if, under grouped CV, the pooled macro-F1 difference is positive, its 95% paired bootstrap CI (2,000 resamples) excludes 0, and the Holm-corrected paired permutation p (10,000 swaps; family {H1, H2}) is below 0.05, *and* the stratified CI also excludes 0.
- **H3: supported** if both gain(MEDIUM) − gain(LOW) and gain(HIGH) − gain(LOW) have a 95% bootstrap CI above 0 under grouped CV; "partly supported" if exactly one does.
- **C1: cost confirmed** if the 95% CI of the MONO specificity change lies entirely below 0.

All numbers below are in `results/hypothesis_results.csv` and `results/final_metrics.json`. The data is the full annotated file: 6,118 comments, 37 videos.

## H1: supported

| | Grouped CV (primary) | Stratified CV |
|---|---:|---:|
| macro-F1, standard → csaware_full (pooled) | 0.694 → 0.712 | 0.696 → 0.732 |
| difference [95% CI] | +0.018 [+0.003, +0.034] | +0.036 [+0.021, +0.052] |
| permutation p (Holm) | 0.017 (0.034) | 0.0001 |
| folds won | 4 / 5 | 5 / 5 |
| McNemar on accuracy (csaware_full only correct / standard only correct) | 362 / 405, p = 0.129 | 371 / 339, p = 0.245 |

The macro-F1 gain is reliable in both schemes, and it is half as large on unseen videos. The gain is in **macro-F1, not accuracy**. Under grouped CV, csaware_full gets fewer comments right overall (0.836 vs 0.843), because it trades extra false positives for recall on the minority class. The direction also holds in all 12 representation × model × scheme combinations of the full grid.

## H2: not supported

| | Grouped CV | Stratified CV |
|---|---:|---:|
| difference [95% CI] | −0.004 [−0.014, +0.006] | +0.004 [−0.005, +0.014] |
| permutation p (Holm) | 0.418 (0.418) | 0.382 |
| folds won | 2 / 5 | 3 / 5 |

Normalisation alone (Kazakh-letter folding, homoglyph repair, repeat squashing) has no detectable effect. The csaware_full gain therefore comes from the language-tag features.

## H3: not supported

Recall gain, csaware_full − standard [95% bootstrap CI]:

| Group | Grouped CV | Stratified CV |
|---|---:|---:|
| CS-LOW (306) | +0.144 [+0.092, +0.196] | +0.124 [+0.069, +0.180] |
| CS-MEDIUM (288) | +0.101 [+0.038, +0.160] | +0.115 [+0.063, +0.170] |
| CS-HIGH (290) | +0.121 [+0.069, +0.172] | +0.162 [+0.103, +0.217] |
| MEDIUM − LOW | −0.043 [−0.124, +0.037] | −0.010 [−0.087, +0.067] |
| HIGH − LOW | −0.023 [−0.095, +0.053] | +0.038 [−0.043, +0.116] |

Every density group gains significantly, but the gain does not grow with density: under grouped CV LOW gains most. The original expectation that tags help *especially* in heavily mixed comments is not borne out. With about 300 comments per group, differences smaller than about 0.08 could not be detected either way.

## C1: cost confirmed

| | Grouped CV | Stratified CV |
|---|---:|---:|
| MONO specificity, standard → csaware_full | 0.900 → 0.872 | 0.913 → 0.897 |
| change [95% CI] | −0.029 [−0.038, −0.020] | −0.016 [−0.025, −0.008] |
| false positives | 521 → 672 | 454 → 540 |

## Summary

| | Verdict | Effect on unseen videos (grouped CV) |
|---|---|---|
| H1 | **supported** | macro-F1 +0.018; recall 0.502 → 0.624; accuracy 0.843 → 0.836 |
| H2 | **not supported** | macro-F1 −0.004 |
| H3 | **not supported** | gain similar across densities |
| C1 | **cost confirmed** | specificity −0.029 |

These verdicts confirm the descriptive verdicts made from the stored Weeks 7–8 tables before the rerun (`results/historical/hypothesis_evidence.csv`).
