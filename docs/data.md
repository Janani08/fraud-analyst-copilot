# Data and Feature Engineering

## Dataset

- Source: [PaySim – Synthetic Financial Datasets for Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1)
- License: CC BY-SA 4.0
- Total transactions: 6,362,620
- Fraudulent transactions: 8,213
- Fraud rate: 0.1291%
- Temporal coverage: 743 simulated hours

## Data Quality

Initial profiling identified no missing values, duplicate rows or negative transaction amounts. Automated validation checks enforce schema requirements, valid transaction categories, monetary values, timestamps and binary labels.

## Leakage Prevention

All four balance columns are excluded from model training following the dataset author's warning regarding simulated fraud cancellation.

The existing fraud flag is excluded to support independent risk prediction. Account identifiers are retained for investigation but excluded from model inputs.

## Feature Engineering

- Log-transformed transaction amount.
- Cyclical hour-of-day encoding using sine and cosine.
- One-hot encoding of five transaction categories.
- Explicit feature allowlisting.

## Temporal Validation Strategy

| Partition | Simulated hours |
|---|---|
| Training | 1–445 |
| Validation | 446–594 |
| Testing | 595–743 |

Chronological splitting reflects prospective fraud detection. Model selection and threshold optimization will use validation data, while the test partition is reserved for final evaluation.

## Evaluation Strategy

Given the 0.1291% fraud rate, model evaluation will prioritize
precision, recall, PR-AUC and detection performance under
limited analyst review capacity.

## Dataset Acquisition

Authenticate with Kaggle using a private API token and run:

```bash
mkdir -p data/raw
uvx --python 3.12 --from kaggle --with six kaggle datasets download -d ealaxi/paysim1 -p data/raw --unzip
```

Raw data and credentials are excluded from version control.

## Limitations

PaySim is synthetic and cannot establish real-world banking performance. Fraud occurs only in TRANSFER and CASH_OUT transactions in this dataset.