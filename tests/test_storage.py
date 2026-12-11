import duckdb
import pandas as pd
import pytest

from fraud_analyst_copilot.investigation import investigate_transaction
from fraud_analyst_copilot.storage import load_case_evidence


@pytest.fixture
def stored_transactions(tmp_path):
    transactions = pd.DataFrame({
        "transaction_id": [0, 1, 2, 3, 4, 5],
        "step": [1, 2, 3, 4, 4, 5],
        "type": ["TRANSFER"] * 6,
        "amount": [100.0, 200.0, 300.0, 5000.0, 600.0, 700.0],
        "nameOrig": ["A", "X", "Y", "A", "A", "A"],
        "nameDest": ["X", "B", "Z", "B", "B", "B"],
    })

    path = tmp_path / "transactions.parquet"

    duckdb.from_df(transactions).write_parquet(str(path))

    return path, transactions.set_index("transaction_id")


def test_relevant_evidence(stored_transactions):
    path, _ = stored_transactions

    evidence = load_case_evidence(path, 3)

    assert evidence.index.tolist() == [0, 1, 3]


def test_investigation_parity(stored_transactions):
    path, transactions = stored_transactions

    evidence = load_case_evidence(path, 3)

    assert investigate_transaction(
        evidence, 3
    ) == investigate_transaction(
        transactions, 3
    )


def test_missing_transaction(stored_transactions):
    path, _ = stored_transactions

    with pytest.raises(ValueError, match="Transaction not found"):
        load_case_evidence(path, 999)