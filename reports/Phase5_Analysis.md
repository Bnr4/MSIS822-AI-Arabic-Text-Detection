# Phase 5 – Analysis and Interpretation

## Model comparison (Task 5.1)
The 23 configurations are documented in the Phase 4 README and final combined results. AraBERT + MLP achieved the highest validation macro F1 (98.16%) and observed test macro F1 (97.50%). Contextual embeddings and nonlinear classification may explain this advantage, but the comparison does not isolate causal effects. TF-IDF outperformed handcrafted-only configurations. Linear SVM test macro F1 increased from 96.45% with TF-IDF to 97.13% with hybrid features and 97.16% with extended hybrid features. Assigned-only features achieved 62.60–64.94% test macro F1. Tuning improved validation performance but did not improve the corresponding test results. The tuned extended hybrid SVM (C=0.1) is selected for coefficient analysis using validation macro F1 (97.72%); the default extended hybrid SVM had the highest observed traditional test macro F1 (97.16%).

## Error interpretation
The selected model made 103 errors out of 6,375 texts. Human error rate was 2.98%, versus 1.27% for AI. Llama accounted for 43 of 65 AI errors. The polishing subset had the highest error rate (2.58%), possibly because polishing retains human stylistic patterns. These observations are descriptive and dataset-specific.

## Task 5.2 – Coefficient analysis
The saved tuned Linear SVM (C=0.1) yielded 20,012 coefficients. Positive weights favor AI; negative weights favor Human. The strongest handcrafted feature was average sentence length (-0.590979); word count (+0.476694) and word frequency entropy (-0.436439) followed. Entropy was the strongest assigned feature. Coefficients are conditional model weights, not causal effects; feature scaling limits cross-group comparisons.

| feature                |   coefficient | feature_type   |   absolute_importance | direction   |
|:-----------------------|--------------:|:---------------|----------------------:|:------------|
| word_frequency_entropy |     -0.436439 | Assigned       |              0.436439 | Human       |
| function_words_count   |     -0.115585 | Assigned       |              0.115585 | Human       |
| short_word_ratio       |     -0.093592 | Assigned       |              0.093592 | Human       |
| letter_ratio           |      0.082078 | Assigned       |              0.082078 | AI          |
| double_quotes_count    |     -0.006983 | Assigned       |              0.006983 | Human       |

Results and figures are stored in reports/results and reports/figures. Within-group feature ordering was verified against the linguistic and assigned extraction scripts; UTF-8 source literals were checked.

The largest positive TF-IDF weights include مما (2.404033), حيث (1.984468), and مثل (1.841612); the largest negative weights include ما (-1.481621), وذلك (-1.417972), and وكذا (-1.324587). These are dataset-specific associations, not universal authorship indicators.
