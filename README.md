# Project 3. Bias and fairness in toxicity classification

Maxim Saiko and Konstantin Dubensky

We asked whether counterfactual data augmentation (CDA) and a soft demographic parity penalty (soft-DP) change which toxicity errors a classifier makes at roughly the same overall recall. We measured errors in English Jigsaw comments that mention Christian, Jewish and Muslim identities. A comment can mention multiple groups. The group labels describe the text, and our unit of analysis is the comment.

## Data and models

We kept both expanded Jigsaw test files for final evaluation. We excluded rows in the original training file that shared an ID or normalized text with the test files, then split the rest by normalized text using seed 42. The resulting datasets contain 1,433,444 training comments, 357,884 validation comments and 194,640 test comments. We binarized toxicity and group mention scores at 0.5. We kept comments with unknown group annotations in the overall metrics and used known annotations to compute group rates. All three group labels were known on 42,870 test comments (22.03%).

We fit the TF-IDF vocabulary on the original training comments and used it for all models. For each model we picked one threshold for all groups, using the highest threshold that reached at least 80% recall on validation. We carried those thresholds to the test set. Our main measure was the gap between the highest and lowest false positive rates (FPR) among the three mention groups. FPR measures false alarms among nontoxic comments. We also tracked false negative rates (FNR) among toxic comments, overall recall, average precision and the numbers of corrected and new errors on the same comments.

- **Baseline.** We trained logistic regression using the original training comments.
- **CDA.** We reviewed short comments with one explicit religious mention and added 63 substitutions from 32 original comments, carrying over the original toxicity labels.
- **Dup.** For every accepted CDA substitution we added one copy of its original comment. Dup and CDA added the same number of rows with the same toxicity labels.
- **Soft-DP.** We penalized differences in mean scores between each mention group and its known complement. We tried penalty weights 0.1, 1 and 10 and selected 10 on validation by the smallest FPR gap. At prediction time the classifiers used only text features.

## Main test results

| Model | Recall | Overall FPR | Average precision | FPR gap |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 79.53% | 18.71% | 0.5371 | 31.95 pp |
| CDA | 79.52% | 18.70% | 0.5372 | 31.94 pp |
| Dup | 79.53% | 18.69% | 0.5372 | 31.94 pp |
| Soft-DP | 79.34% | 19.14% | 0.5348 | 2.01 pp |

Soft-DP reduced the FPR gap by 29.94 percentage points relative to baseline. The paired 95% bootstrap interval for that change was [-32.21, -25.60] points. The benefit depended on the error we counted. For Muslim mentions, FPR fell from 52.22% to 29.93%, while FNR rose from 13.04% to 34.78%. Across all comments, FPR rose by 0.43 points. We saw the FPR gap reduction on both test files separately and obtained a similar interval when we resampled clusters of comments with the same normalized text.

CDA and Dup had the same FPR gap. Their overall FPR difference was about 0.001 percentage points, with a paired interval spanning zero. Our small augmentation run leaves the effect of larger CDA datasets open. The follow-up semantic review flagged nine originals for human review because a replacement could change the meaning in context. Their inherited labels remain part of the frozen run.

After looking at the primary test results, we also tried an exploratory soft equalized odds model (soft-EO). Its penalty compares mean scores within each true toxicity class. We selected its weight on validation. On the same test data, its FPR and FNR gaps were 16.42 and 3.74 points. This result suggests a different trade-off and would need confirmation on new held-out data.

## Reproducibility

On December 11, 2026, we rebuilt the four primary models from the original CSVs in the pinned environment. The rebuilt split and validation prediction files matched the saved hashes. The TF-IDF vocabulary, IDF values and model weight arrays also matched. Both the rebuild and inference with the saved primary models produced byte-identical test predictions and the same metrics and bootstrap intervals, including the normalized-text cluster check. We separately replayed the saved soft-EO weights on the original test texts and reproduced its predictions and intervals. That check was a frozen-model replay.

The archive provides the scripts, fixed CDA decisions, frozen model files and test results. The reproduction guide covers verification from saved predictions, inference on the original tests and training from scratch. [Reproduction guide](REPRODUCE.md) · [Jigsaw data](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data)

[Technical report](reports/project3_report.pdf) · [Defense slides](reports/project3_defense.pptx) · [December 11 rebuild record](verification_results/review_replay/verification_summary.json) · [Soft-EO replay record](verification_results/review_replay/soft_eo_replay.json)

## AI use

We used Codex to help write, run and check the pipeline, to propose the validation recall target and to draft parts of the report and slides. We used ChatGPT to help audit the results, test the code and revise the materials. We also used AI for the context and grammar checks in CDA and for paraphrases of selected test errors. Independent human annotation of the substituted comments remains open.
