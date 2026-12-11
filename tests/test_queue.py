import duckdb
import numpy as np
import pandas as pd
import pytest

from fraud_analyst_copilot.queue import build_alert_queue


class MockModel:
    def predict_proba(self, features):
        scores = np.linspace(0.1, 0.9, len(features))
        return np.column_stack([1 - scores, scores])


@pytest.fixture
def transaction_path(tmp_path):
    transactions = pd.DataFrame({
        "transaction_id": [0, 1, 2, 3, 4],
        "step": [400, 594, 595, 600, 700],
        "type": ["TRANSFER"] * 5,
        "amount": [100.0, 200.0, 300.0, 400.0, 500.0],
    })

    path = tmp_path / "transactions.parquet"

    with duckdb.connect() as conn:
        conn.from_df(transactions).write_parquet(str(path))

    return path


def test_temporal_filter(transaction_path):
    queue = build_alert_queue(
        transaction_path, MockModel(), capacity=0.5
    )

    assert len(queue) == 3
    assert (queue["step"] > 594).all()


def test_risk_ranking(transaction_path):
    queue = build_alert_queue(
        transaction_path, MockModel(), capacity=0.5
    )

    assert queue["risk_score"].is_monotonic_decreasing
    assert queue.iloc[0]["transaction_id"] == 4


def test_review_capacity(transaction_path):
    queue = build_alert_queue(
        transaction_path, MockModel(), capacity=0.5
    )

    assert queue["flagged"].sum() == 1

def test_tied_scores_respect_capacity(transaction_path):
    class TiedScoreModel:
        def predict_proba(self, features):
            scores = np.array(
                [0.9, 0.8, 0.8], dtype=np.float32
            )
            return np.column_stack([1 - scores, scores])

    queue = build_alert_queue(
        transaction_path,
        TiedScoreModel(),
        capacity=0.5,
    )

    assert queue["flagged"].sum() == 1