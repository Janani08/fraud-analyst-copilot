import pandas as pd
import pytest

from fraud_analyst_copilot.data import validate_transactions


@pytest.fixture
def transactions():
    return pd.DataFrame({
        "step": [1],
        "type": ["TRANSFER"],
        "amount": [500.0],
        "nameOrig": ["C001"],
        "oldbalanceOrg": [1000.0],
        "newbalanceOrig": [500.0],
        "nameDest": ["C002"],
        "oldbalanceDest": [200.0],
        "newbalanceDest": [700.0],
        "isFraud": [0],
        "isFlaggedFraud": [0],
    })


def test_valid_transactions(transactions):
    validate_transactions(transactions)


def test_missing_column(transactions):
    with pytest.raises(ValueError, match="Missing columns"):
        validate_transactions(transactions.drop(columns=["amount"]))


@pytest.mark.parametrize(
    "column, value",
    [
        ("amount", -100.0),
        ("amount", float("inf")),
        ("type", "UNKNOWN"),
        ("isFraud", 2),
        ("step", -1),
    ],
)
def test_invalid_transactions(transactions, column, value):
    transactions[column] = value

    with pytest.raises(ValueError):
        validate_transactions(transactions)


def test_empty_dataset(transactions):
    with pytest.raises(ValueError, match="Dataset is empty"):
        validate_transactions(transactions.iloc[:0])