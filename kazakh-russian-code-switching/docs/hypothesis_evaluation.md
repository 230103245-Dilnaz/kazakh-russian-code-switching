# Hypothesis evaluation

## Where the hypotheses come from

The project's research question appears in notebook 03 and in the shared research framing of the sentiment repository. It asks whether preprocessing that respects Kazakh letters and adds word-level language tags helps a linear classifier detect code-switching, especially in short, heavily mixed comments, and whether the effect differs by code-switch density. The Weeks 7–8 report gave preliminary observations "to be confirmed in weeks 9–10". The hypotheses below restate that question in testable form. The labels H1–H3 and C1 are introduced here; the statements are not new claims.

| ID | Statement |
|---|---|
| H1 | Code-switch-aware preprocessing with language-tag features (csaware_full) gives higher macro-F1 than standard preprocessing. |
| H2 | Code-switch-aware text normalisation alone (csaware_text) gives higher macro-F1 than standard preprocessing. |
| H3 | The recall gain of csaware_full over standard is larger for MEDIUM and HIGH density comments than for LOW density comments. |
| C1 | Cost check: csaware_full lowers specificity on monolingual (MONO) comments. |

The reference configuration is LR + TF-IDF word+char, as in the Weeks 7–8 report. **Primary protocol: video-grouped CV**; stratified CV is secondary.

## Decision rules (fixed before the comment-level rerun; implemented in `src/final_pipeline.py::decide`)

- **H1, H2: supported** if, under grouped CV, the pooled macro-F1 difference is positive, its 95% paired bootstrap CI excludes 0, and the Holm-corrected paired permutation p < 0.05, *and* the stratified CI also excludes 0. A one-scheme result is reported as "supported only under … CV".
- **H3: supported** if both gain differences, gain(MEDIUM) − gain(LOW) and gain(HIGH) − gain(LOW), have a 95% bootstrap CI above 0 under grouped CV. "Partly supported" if exactly one does.
- **C1: cost confirmed** if the 95% CI of the MONO specificity change lies entirely below 0.

## Evaluation on the available evidence (stored Weeks 7–8 results)

The stored tables give fold means, fold standard deviations and pooled out-of-fold counts (recovered exactly; see the final report, section 4.2). They do not contain comment-level predictions, so the paired tests in the decision rules **cannot be computed yet**. The verdicts below are therefore descriptive. Each states what the comment-level rerun would decide.

### H1: supported in direction; strength under grouped CV unresolved

| Evidence | Stratified | Grouped |
|---|---:|---:|
| macro-F1 difference, LR word+char (fold mean) | +0.037 | +0.017 |
| largest fold std of the two systems | 0.012 | 0.026 |
| configurations where csaware_full > standard | 6 / 6 | 6 / 6 |
| recall YES (standard → csaware_full) | 0.477 → 0.611 | 0.502 → 0.623 |

The direction is consistent across all 12 representation × model × scheme combinations. Under stratified CV the difference is about three fold standard deviations. Under grouped CV it is smaller than one. Fold-level and comment-level paired tests are needed before calling the grouped-CV gain reliable.

### H2: not supported

| Evidence | Stratified | Grouped |
|---|---:|---:|
| macro-F1 difference, LR word+char | +0.004 | −0.004 |
| configurations where csaware_text > standard | 4 / 6 | 2 / 6 |

Normalisation alone (Kazakh-letter folding, homoglyph repair, repeat squashing) does not improve detection. All differences are at most 0.005 in size, below fold variability, and change sign between configurations. The csaware_full gain therefore comes from the language-tag features, which agrees with the ablation design in notebook 03.

### H3: not supported as stated

Recall change, csaware_full − standard:

| Group | Stratified | Grouped |
|---|---:|---:|
| CS-LOW (306) | +0.121 | +0.141 |
| CS-MEDIUM (288) | +0.115 | +0.097 |
| CS-HIGH (290) | +0.166 | +0.124 |

The gain is not ordered by density. MEDIUM gains least in both schemes, and under grouped CV LOW gains most. The improvement applies broadly to all code-switched comments. The Weeks 7–8 claim that the gain was "largest on MEDIUM/HIGH" does not hold for MEDIUM. With about 300 comments per group (Wilson intervals of roughly ±0.05), differences between these gains cannot be separated from noise.

### C1: cost observed

| | Stratified | Grouped |
|---|---:|---:|
| MONO specificity, standard → csaware_full | 0.913 → 0.898 | 0.900 → 0.871 |
| change | −0.015 | −0.030 |
| extra false positives | 81 | 155 |

Because MONO has 5,234 comments, a 3-point specificity loss adds more false positives (155) than the extra true positives gained (107 under grouped CV: 444 → 551). Precision for YES drops from 0.460 to 0.449 under grouped CV. Macro-F1 still improves because recall on the minority class rises more.

## Summary

| | Verdict | Needed for a confirmatory verdict |
|---|---|---|
| H1 | supported in direction | comment-level rerun: paired permutation + Holm under grouped CV |
| H2 | not supported | the rerun adds CIs; the stored grouped-CV difference is already negative |
| H3 | not supported as stated | larger density groups, or bootstrap CIs from the rerun |
| C1 | cost observed | CI from the rerun |

Running `python src/final_pipeline.py --data data/private/df_with_density.csv` writes the confirmatory statistics to `results/hypothesis_results.csv` and the verdicts to `results/final_metrics.json → hypotheses`. If those verdicts differ from the descriptive verdicts above, update this file and the README with the rerun values.
