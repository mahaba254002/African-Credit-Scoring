# African Credit Scoring Challenge

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![ML Models](https://img.shields.io/badge/Models-LightGBM%20%7C%20XGBoost%20%7C%20CatBoost-green)
![Task](https://img.shields.io/badge/Task-Binary%20Classification-orange)

A credit scoring model for African micro-lending, built for a Zindi competition. It predicts whether a borrower will default on a loan.

**What makes it hard**

- **Cross-country generalisation.** The training data is Kenyan; the test set covers Kenya and Ghana.
- **Extreme imbalance.** Only 1.8% of loan records are defaults (1,258 of 68,654).
- **Co-funded loans.** One loan can appear in several rows, one per lender, so rows are not independent.

## Results

Scores are out-of-fold, from 5-fold cross-validation **grouped by customer**: every borrower's loans sit in a single fold, so each score is measured on borrowers the model never saw in training.

| Model | ROC AUC |
| :--- | :--- |
| LightGBM | 0.990 |
| XGBoost | 0.992 |
| CatBoost | 0.996 |
| **Ensemble (equal weights)** | **0.996** |

For the ensemble at the F1-optimal threshold (0.74):

| Metric | Value |
| :--- | :--- |
| PR-AUC (average precision) | 0.881, against a 0.018 baseline |
| F1 on defaults | 0.836 |
| Precision on defaults | 0.791 |
| Recall on defaults | 0.886 |

With 1.8% positives, ROC AUC is a flattering metric, so PR-AUC and F1 are the numbers to judge this model by. It finds about nine defaults in ten, and roughly one in five of its default flags is a false alarm.

![PR Curve](pr_curve.png)
![Confusion Matrix](oof_confusion_matrix.png)

## A leakage bug, found and fixed

An earlier version of this project reported an out-of-fold AUC of 0.9997 and an F1 of 0.97. Those numbers were wrong, for two reasons:

1. **Target leakage in a feature.** `cust_default_rate` was the mean of `target` per customer over the whole training set. Each row's feature therefore included that row's own label. It was the model's most important feature.
2. **Leaky validation split.** Folds were split by row at random, so the same borrower, and even the two lender rows of the same loan, appeared in both training and validation.

The fix:

- Customer and lender default history is now **causal**. For each loan it counts only earlier loans that were already due before this loan was disbursed. A row can never see its own outcome or the outcome of a loan that was still running.
- Validation uses `StratifiedGroupKFold` grouped by `customer_id`.

| | Before | After |
| :--- | :--- | :--- |
| Ensemble ROC AUC | 0.9988 | 0.9929 |
| F1 on defaults | 0.968 | 0.833 |

Both columns come from running the two versions of `credit_scoring_pipeline.py` on the same data with LightGBM and XGBoost only, so that the comparison changes one thing. Adding CatBoost to the fixed version gives the headline results above. The AUC barely moved; the F1, which is what a lender would act on, dropped by 13 points. That gap is the size of the illusion the leak created.

`african_credit_scoring.ipynb` is the original exploratory notebook and still contains the leaky feature; `model_comparison.png` and `oof_pr_confusion.png` were produced by it. Use the script for correct results.

## Pipeline

### Features (68)

- **Loan economics.** `repayment_ratio` (amount to repay over amount lent, a proxy for the cost of credit), interest amount, daily repayment, lender share.
- **Prior history, causal.** For each customer and each lender: number of earlier completed loans, number that defaulted, and the default rate, as known on the disbursement date.
- **Timing.** Day of month, day of year, weekend and month-end flags for disbursement and due dates, loan term.
- **Co-funding.** Number of lenders per loan and the spread of their shares.
- **Macro-economics.** Inflation, exchange rate, interest rates and unemployment by country and year.

### Models

LightGBM, XGBoost and CatBoost, each with class weighting for the imbalance and early stopping, averaged into an ensemble. The script still runs without CatBoost if it is not installed.

### Threshold

The decision threshold is chosen on the out-of-fold predictions to maximise F1, since the default 0.5 is a poor choice at this level of imbalance.

### What the model relies on

![Feature Importance](feature_importance.png)

`repayment_ratio` and `lender_repay_ratio` lead, followed by timing features and the lender's prior default rate.

## Takeaways

1. **A score that looks too good usually is.** An AUC of 0.9997 on a problem with 1.8% positives should have been a warning. The first thing to check is whether any feature is built from the label.
2. **Features built from the target need a time boundary.** "This customer's default rate" is only legitimate if it uses outcomes that were known when the loan was made. Computing it over the whole table hands the model the answer.
3. **The validation split has to match how the model will be used.** Rows here are not independent: borrowers repeat and loans are split across lenders. Splitting by row tests memory; splitting by customer tests generalisation.
4. **Pick the metric for the decision, not for the headline.** Fixing the leak moved AUC by 0.006 and F1 by 0.13. On rare events AUC hides most of what matters, so precision, recall and PR-AUC are reported alongside it.
5. **Simple signals carry most of the weight.** The cost of the loan (`repayment_ratio`) and the lender's own track record are the strongest predictors. None of the macro-economic indicators is among the twenty most important features, which is expected with a single training country.
6. **An ensemble helps a little, not a lot.** The three boosted-tree models agree closely. The ensemble's AUC (0.996) matches CatBoost on its own, and adding CatBoost to the other two moved F1 only from 0.833 to 0.836.
7. **What is still unproven.** The model has never been scored on Ghanaian loans with known outcomes, so the cross-country claim remains a hypothesis.

## Limitations

- The threshold is tuned on the same out-of-fold predictions it is reported on, so the F1 is slightly optimistic.
- Customer volume features (`cust_n_loans`, average and maximum amount) are computed over the whole dataset, including a customer's later loans. They use no labels, but a live system would only know the past.
- No Ghanaian loans are in the training data, so performance in Ghana is not measured here.

## How to run

```bash
pip install lightgbm xgboost catboost scikit-learn pandas numpy matplotlib seaborn
python credit_scoring_pipeline.py
```

It prints the scores, saves the three plots and writes `submission.csv`.

## Files

- `credit_scoring_pipeline.py`: training, validation and inference.
- `african_credit_scoring.ipynb`: original exploratory notebook (see the note above).
- `economic_indicators.csv`: macro-economic indicators by country and year.
- `submission.csv`: predictions for the test set.
- `VariableDefinitions.txt`: column descriptions.
