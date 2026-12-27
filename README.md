# Customer Churn Prediction

**Can a telecom team identify subscribers likely to leave three months ahead?** This project uses nine months of activity to predict churn status at the end of month 12. It includes a reproducible training pipeline, a model comparison, a held-out evaluation and an interactive Streamlit demo.

The selected Random Forest flagged 71 of 623 held-out customers. Of these, 67 churned. Another 30 churners were missed. That trade-off matters when deciding whom to contact.

![Held-out confusion matrix, ROC and precision-recall curves](reports/figures/test.png)

## Run locally

Use Python 3.10 and a terminal in the project root. The original CSV is included. The commands below build the model from source.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [the local app](http://127.0.0.1:8502). On Windows, double-click **Start-Churn.cmd** after setup. On Linux or macOS use `python3.10 -m venv .venv` and replace the Windows interpreter path with `.venv/bin/python`. Only load joblib files you trust.

To download the data again, run `python -m src.data` with the environment active. The downloader verifies the CSV checksum before replacing the local copy. Training also checks it. A rerun replaces generated reports and the model.

## 1 · Understand the data

[Iranian Churn (2020), UCI Machine Learning Repository](https://doi.org/10.24432/C5JW3Z) contains 3,150 subscriber records. The data are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [source and data dictionary](data/README.md) for attribution, transformations and time windows.

The positive class is churn. Across the file, 495 customers churned (15.7%). An always-stay rule looks accurate in this setting but finds no churners.

## 2 · Audit and split before exploring

[Data preparation](src/data.py) standardizes whitespace and column names, validates labels and checks numeric domains. The file contains zero missing cells, 300 repeated full rows beyond their first occurrence and 365 repeated profiles after feature selection. Without unique IDs, equal rows may represent distinct subscribers. We preserve their counts and group by all nine model inputs. This also keeps conflicting outcomes for identical inputs together.

A shuffled stratified group split (seed 42, first of five folds) reserved 623 records including 97 churners. The remaining 2,527 include 398 churners. The grouping constraint makes the ratio approximate. Every split checks that zero profiles overlap. See the [audit](reports/audit.json).

![Outcome and churn rates by complaint and tariff](reports/figures/cohort.png)

Among training customers, 82.1% of those with a complaint churned versus 10.2% without one. Only 195 had a contract plan. Their 1.5% churn rate should be interpreted with that small sample in mind. These associations do not establish causality.

![Usage and tenure distributions within each outcome](reports/figures/usage.png)

The histograms normalize each outcome separately so the larger group does not dominate. SMS usage is right-skewed. Training customers sent a median of 21 texts versus a mean of 74.2. [Training statistics](reports/training_summary.csv) show the distribution of each input.

## 3 · Prevent leakage and overfitting

- The feature allowlist excludes churn, activity status (a close proxy), opaque customer value, age and age group. UCI places predictors in months 1–9. Status is excluded conservatively even though it is recorded before the outcome.
- [Model pipelines](src/modeling.py) fit numeric median imputation, scaling, categorical mode imputation and one-hot encoding inside each training fold. Validation customers never determine preprocessing statistics. Unseen categories are ignored by the encoder.
- The same five grouped folds (seed 43) compare each model. Logistic regression provides a linear reference, a tree learns rules, a forest averages trees and boosting adds trees sequentially to correct errors. Leaf-size limits reduce memorization.
- Overfitting occurs when patterns learned on training rows generalize poorly. The tree falls from 0.939 training average precision to 0.697 validation AP. The forest also has a gap (0.980 to 0.868). The split checks reduce leakage risk but cannot establish customer identity or simulate a new time period.

![Training and validation comparison](reports/figures/comparison.png)

## 4 · Compare models and choose one

Average precision (AP) summarizes precision along the recall curve. It rewards ranking churners early when outreach capacity is limited. Selection uses **mean fold AP**. Other metrics below pool out-of-fold predictions, using 0.50 for class decisions. The prior baseline estimates prevalence separately in each fold.

| Model | Mean AP ± SD | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.868 ± 0.026 | 0.969 | 0.922 | 0.809 | 0.658 | 0.726 |
| Gradient Boosting | 0.855 ± 0.025 | 0.964 | 0.919 | 0.799 | 0.651 | 0.717 |
| Logistic Regression | 0.743 ± 0.043 | 0.922 | 0.899 | 0.867 | 0.425 | 0.570 |
| Decision Tree | 0.697 ± 0.024 | 0.876 | 0.902 | 0.684 | 0.696 | 0.690 |
| Base rate | 0.157 ± 0.010 | 0.481 | 0.842 | 0 | 0 | 0 |

[Full comparison including confusion counts](reports/comparison.csv) · [Individual folds](reports/folds.csv)

The forest leads by about 0.013 AP over boosting. Fold variability is larger than the difference, so the ranking may change on new cohorts. Precision is the fraction of alerts that are correct. Recall is the fraction of churners detected. F1 balances both. ROC-AUC measures ranking across positive and negative pairs.

## 5 · Evaluate and serve

[Training](train.py) refits the winner on all training rows and evaluates it on the untouched holdout. The [test results](reports/test.json) give **94.54% accuracy, 94.37% precision, 69.07% recall, 0.7976 F1, 0.9863 ROC-AUC and 0.9407 AP**.

| Actual outcome | Predicted stay | Predicted churn |
|---|---:|---:|
| Stayed | 522 | 4 |
| Churned | 30 | 67 |

The test AP is higher than typical validation performance. Treat it as one sample. For a retention campaign, compare outreach cost with the cost of misses using validation data before changing the threshold. A churn model cannot say which customers would respond to an offer.

The [app](app.py) loads the fitted pipeline, training bounds and threshold from `models/churn.joblib`. Its score is uncalibrated. Try toggling the complaint field while keeping other inputs fixed. This demonstrates model sensitivity, not a causal effect. [Tests](tests/) check metrics, integrity, split isolation, missing and unfamiliar values, saved predictions and the actual form submission.

## Limits and next experiment

This is one historical provider. No customer IDs or independent later cohorts are available. Repeated records can still affect sample weights. Before operational use, verify field availability at scoring time, validate on newer customers, check subgroup errors and score calibration, and monitor drift. Avoid repeatedly tuning against this test set.
