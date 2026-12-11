# Bias and fairness in toxicity classification

HSE DSBA-26, NLP Project 3  
Maxim Saiko and Konstantin Dubensky

## Research question

We asked whether counterfactual data augmentation (CDA) and a soft demographic parity penalty (soft-DP) change which toxicity errors a classifier makes at similar overall recall. We compared false alarms and missed toxicity in comments that mention Christian, Jewish or Muslim groups.

## Data

We used English comments from Jigsaw Civil Comments. Our split contains 1,433,444 training comments, 357,884 validation comments and 194,640 test comments. Group labels describe mentions in the text, and a comment can mention several groups. About 78% of test comments lacked all three mention scores. We included these comments in the overall metrics and kept unknown scores out of the corresponding group comparisons. [Jigsaw dataset](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data)

## Approach

All four models use logistic regression and the same TF-IDF features. We selected one threshold per model on validation to reach at least 80% overall recall, then kept that threshold for the test set.

| Model | Training setup |
| --- | --- |
| Baseline | Original training data |
| CDA | Added 63 comments with a substituted group mention |
| Dup | Added 63 matched copies of the original comments to isolate the effect of replacing a mention |
| Soft-DP | Penalized differences in average toxicity scores between each mention group and its known complement |

## Results

| Model | Test recall | Overall false positive rate | False positive rate gap |
| --- | ---: | ---: | ---: |
| Baseline | 79.53% | 18.71% | 31.95 pp |
| CDA | 79.52% | 18.70% | 31.94 pp |
| Dup | 79.53% | 18.69% | 31.94 pp |
| Soft-DP | 79.34% | 19.14% | 2.01 pp |

The gap is the difference between the highest and lowest false positive rates across the three groups. Soft-DP narrowed that gap. In comments mentioning Muslims, the false positive rate fell from 52.22% to 29.93%, while the share of toxic comments missed rose from 13.04% to 34.78%. CDA and Dup had the same gap and differed on 13 test decisions. That comparison covers a small set of substitutions whose labels would benefit from independent human review.

We also tested an exploratory soft equalized odds model (soft-EO). Its false positive and false negative rate gaps were 16.42 and 3.74 percentage points. We designed this follow-up after inspecting the primary test results.

[Technical report](reports/project3_report.pdf) · [Defense slides](reports/project3_defense.pptx)

## AI use

We used AI to help debug the code and check that the pipeline worked. We also asked it to recalculate key metrics and check whether our interpretation matched the results. AI helped review the CDA substitutions and edit the report and slides.
