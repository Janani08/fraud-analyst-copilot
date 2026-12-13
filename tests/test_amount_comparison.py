from fraud_analyst_copilot.investigation import (
    compare_transaction_amount,
)


def test_amount_exceeds_historical_maximum():
    result = compare_transaction_amount(
        1000,
        {
            "average_amount": 100,
            "maximum_amount": 500,
        },
    )

    assert result["amount_to_historical_average_ratio"] == 10
    assert result["amount_to_historical_maximum_ratio"] == 2
    assert result["exceeds_historical_maximum"] is True


def test_amount_within_historical_maximum():
    result = compare_transaction_amount(
        200,
        {
            "average_amount": 100,
            "maximum_amount": 500,
        },
    )

    assert result["amount_to_historical_average_ratio"] == 2
    assert result["amount_to_historical_maximum_ratio"] == 0.4
    assert result["exceeds_historical_maximum"] is False


def test_missing_history():
    result = compare_transaction_amount(
        1000,
        {
            "average_amount": None,
            "maximum_amount": None,
        },
    )

    assert result["amount_to_historical_average_ratio"] is None
    assert result["amount_to_historical_maximum_ratio"] is None
    assert result["exceeds_historical_maximum"] is None


def test_zero_historical_amounts():
    result = compare_transaction_amount(
        1000,
        {
            "average_amount": 0,
            "maximum_amount": 0,
        },
    )

    assert result["amount_to_historical_average_ratio"] is None
    assert result["amount_to_historical_maximum_ratio"] is None
    assert result["exceeds_historical_maximum"] is True


def test_amount_equals_historical_maximum():
    result = compare_transaction_amount(
        500,
        {
            "average_amount": 100,
            "maximum_amount": 500,
        },
    )

    assert result["amount_to_historical_maximum_ratio"] == 1
    assert result["exceeds_historical_maximum"] is False