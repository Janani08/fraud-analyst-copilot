import pandas as pd
import pytest

from fraud_analyst_copilot.investigation import investigate_transaction


@pytest.fixture
def transactions():
    return pd.DataFrame({
        "step": [1, 2, 3, 3, 4],
        "type": ["TRANSFER"] * 5,
        "amount": [100.0, 200.0, 500.0, 900.0, 1000.0],
        "nameOrig": ["A", "A", "A", "A", "A"],
        "nameDest": ["B", "B", "B", "B", "B"],
    })


def test_historical_evidence(transactions):
    result = investigate_transaction(transactions, 2)

    assert result["sender_history"]["transaction_count"] == 2
    assert result["sender_history"]["total_amount"] == 300.0
    assert result["recipient_history"]["transaction_count"] == 2
    assert result["sender_transactions_last_24h"] == 2


def test_no_prior_history(transactions):
    result = investigate_transaction(transactions, 0)

    assert result["sender_history"]["transaction_count"] == 0
    assert result["sender_history"]["average_amount"] is None


def test_unknown_transaction(transactions):
    with pytest.raises(ValueError, match="Transaction not found"):
        investigate_transaction(transactions, 999)