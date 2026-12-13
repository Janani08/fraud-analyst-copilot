import duckdb
import pandas as pd
import pytest

from fraud_analyst_copilot.behavioral_features import HISTORY_SQL
from fraud_analyst_copilot.features import (
    RECIPIENT_FEATURES,
    build_case_features,
    make_features,
)


def test_temporal_history():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE transactions AS
            SELECT * FROM (VALUES
                (0, 1, 'TRANSFER', 10.0, 0, 'A', 'X'),
                (1, 2, 'TRANSFER', 20.0, 0, 'A', 'X'),
                (2, 2, 'TRANSFER', 30.0, 1, 'B', 'X'),
                (3, 25, 'TRANSFER', 40.0, 0, 'A', 'Y'),
                (4, 26, 'TRANSFER', 50.0, 1, 'A', 'X')
            ) AS t(
                transaction_id, step, type, amount,
                isFraud, nameOrig, nameDest
            )
        """)

        df = con.execute(HISTORY_SQL).df()
        df = df.set_index("transaction_id")

        transactions = con.execute("SELECT * FROM transactions").df().set_index("transaction_id")

        for transaction_id in df.index:
            expected = make_features(
                df.loc[[transaction_id]],
                RECIPIENT_FEATURES,
            )

            actual = build_case_features(
                transactions,
                transaction_id,
            )

            pd.testing.assert_frame_equal(
                actual,
                expected,
                check_index_type=False,
            )

        # No previous transactions
        assert df.loc[0, "sender_count"] == 0
        assert df.loc[0, "recipient_count"] == 0

        # Same-hour and future transactions excluded
        assert df.loc[1, "recipient_count"] == 1
        assert df.loc[2, "recipient_count"] == 1
        assert df.loc[1, "recipient_avg_amount"] == 10.0

        # Separate account histories
        assert df.loc[2, "sender_count"] == 0
        assert df.loc[3, "recipient_count"] == 0

        # Exactly 24 hours earlier is included
        assert df.loc[3, "sender_count_24h"] == 2

        # Older transactions excluded from recent history
        assert df.loc[4, "sender_count"] == 3
        assert df.loc[4, "sender_count_24h"] == 2
        assert df.loc[4, "recipient_count_24h"] == 2

        # Historical aggregates
        assert df.loc[4, "sender_avg_amount"] == pytest.approx(
            70 / 3
        )
        assert df.loc[4, "recipient_avg_amount"] == 20.0
        assert df.loc[4, "recipient_max_amount"] == 30.0