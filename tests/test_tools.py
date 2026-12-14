import pandas as pd
import pytest

from fraud_analyst_copilot.tools import (
    get_prior_recipient_transactions,
)


@pytest.fixture
def transactions():
    return pd.DataFrame({
        "step": [1, 2, 3, 4, 4, 5],
        "type": ["TRANSFER"] * 6,
        "amount": [100, 500, 300, 1000, 900, 2000],
        "nameOrig": ["A", "B", "C", "D", "E", "F"],
        "nameDest": ["X", "X", "Y", "X", "X", "X"],
    })


def test_retrieve_largest_transactions(transactions):
    result = get_prior_recipient_transactions(
        transactions, 3, limit=2
    )

    assert result["total_prior_transactions"] == 2
    assert result["returned_transactions"] == 2

    assert [
        row["amount"]
        for row in result["transactions"]
    ] == [500, 100]


def test_exclude_same_hour_and_future(transactions):
    result = get_prior_recipient_transactions(
        transactions, 3
    )

    assert all(
        row["step"] < 4
        for row in result["transactions"]
    )


def test_result_limit(transactions):
    result = get_prior_recipient_transactions(
        transactions, 3, limit=1
    )

    assert result["returned_transactions"] == 1
    assert result["transactions"][0]["amount"] == 500


def test_no_recipient_history(transactions):
    result = get_prior_recipient_transactions(
        transactions, 0
    )

    assert result["total_prior_transactions"] == 0
    assert result["transactions"] == []


@pytest.mark.parametrize("limit", [0, -1, 21, 2.5, True])
def test_invalid_limit(transactions, limit):
    with pytest.raises(ValueError, match="Limit"):
        get_prior_recipient_transactions(
            transactions, 3, limit=limit
        )


def test_unknown_transaction(transactions):
    with pytest.raises(ValueError, match="Transaction not found"):
        get_prior_recipient_transactions(
            transactions, 999
        )