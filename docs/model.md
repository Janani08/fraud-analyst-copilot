# Model Development and Evaluation

## Objective

Prioritize suspicious transactions for analyst investigation using predictive machine learning. The initial implementation establishes a performance benchmark for subsequent improvements.

## Methodology

- Baseline: Logistic Regression with standardization and balanced class weights.
- Candidate: XGBoost with class weighting.
- Eight leakage-aware input features.
- Chronological training, validation and test partitions.
- Fixed random seed for reproducibility.
- Model and threshold selection using validation data.

## Data Distribution

| Partition | Transactions | Fraud cases | Fraud rate |
|---|---:|---:|---:|
| Training | 6,010,937 | 5,007 | 0.0833% |
| Validation | 228,103 | 1,552 | 0.6804% |
| Test | 123,580 | 1,654 | 1.3384% |

Partitions are based on simulated time rather than transaction counts to reflect real-world deployment, where models are trained on historical data and evaluated on future transactions. However, uneven transaction volumes resulted in a disproportionately large training partition (94.47%). The split boundaries will be reconsidered during subsequent model improvements.

## Business Assumption

Assume fraud analysts have the capacity to manually investigate only 1% of all transactions. The model must therefore prioritize the most suspicious transactions within this review limit.

## Validation Results

| Metric | Logistic Regression | XGBoost |
|---|---:|---:|
| Average precision | 0.1681 | 0.3623 |
| ROC-AUC | 0.9239 | 0.9511 |
| Precision | 19.42% | 34.97% |
| Recall | 28.54% | 46.84% |
| True positives | 443 | 727 |
| False positives | 1,838 | 1,352 |
| Review rate | 1.00% | 0.91% |

XGBoost was selected for its superior fraud detection performance within the assumed analyst review capacity. It identified 284 additional fraudulent transactions while generating 486 fewer false positives than Logistic Regression.

## Test Results

| Metric | Fixed threshold | Capacity-limited |
|---|---:|---:|
| Average precision | 0.4821 | 0.4821 |
| ROC-AUC | 0.9482 | 0.9482 |
| Precision | 51.86% | 58.93% |
| Recall | 46.25% | 43.89% |
| True positives | 765 | 726 |
| False positives | 710 | 506 |
| False negatives | 889 | 928 |
| Review rate | 1.19% | 0.997% |

The fixed threshold is determined during validation. Capacity-limited evaluation prioritizes transactions according to their risk scores within the assumed review budget.

## Limitations

- Limited initial feature set.
- Insufficient recall for standalone fraud prevention.
- Uncalibrated risk scores.
- Synthetic data limits real-world generalizability.
- Uneven temporal partition sizes and changing fraud prevalence.

## Planned Improvements

- False-negative analysis.
- Behavioral and transaction history features.
- Hyperparameter and class-weight optimization.
- Reconsideration of temporal split boundaries.
- Evaluation across different analyst review capacities.
- Independent evaluation of improved models.

The current results establish the predictive benchmark for the initial MVP. Model improvements will follow the implementation of the complete investigation workflow.

## Reproducibility

```bash
uv run python -m fraud_analyst_copilot.train data/raw/*.csv
uv run python -m fraud_analyst_copilot.evaluate data/raw/*.csv
uv run python -m fraud_analyst_copilot.evaluate data/raw/*.csv --test
```