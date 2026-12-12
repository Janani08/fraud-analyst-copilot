import duckdb

from fraud_analyst_copilot.features import (
    TRAIN_END,
    VALIDATION_END,
)

HISTORY_SQL = """
SELECT
    transaction_id,
    step,
    type,
    amount,
    isFraud,

    COUNT(*) OVER sender_history
        AS sender_count,

    AVG(amount) OVER sender_history
        AS sender_avg_amount,

    COUNT(*) OVER sender_recent
        AS sender_count_24h,

    COUNT(*) OVER recipient_history
        AS recipient_count,

    AVG(amount) OVER recipient_history
        AS recipient_avg_amount,

    MAX(amount) OVER recipient_history
        AS recipient_max_amount,

    COUNT(*) OVER recipient_recent
        AS recipient_count_24h

FROM transactions

WINDOW
    sender_history AS (
        PARTITION BY nameOrig
        ORDER BY step
        RANGE BETWEEN UNBOUNDED PRECEDING
        AND 1 PRECEDING
    ),
    sender_recent AS (
        PARTITION BY nameOrig
        ORDER BY step
        RANGE BETWEEN 24 PRECEDING
        AND 1 PRECEDING
    ),
    recipient_history AS (
        PARTITION BY nameDest
        ORDER BY step
        RANGE BETWEEN UNBOUNDED PRECEDING
        AND 1 PRECEDING
    ),
    recipient_recent AS (
        PARTITION BY nameDest
        ORDER BY step
        RANGE BETWEEN 24 PRECEDING
        AND 1 PRECEDING
    )
"""


def main():
    con = duckdb.connect()
    con.execute("SET threads = 2")
    con.execute("SET memory_limit = '1GB'")

    con.execute(f"""
        CREATE VIEW transactions AS
        SELECT *
        FROM read_parquet('artifacts/transactions.parquet')
        WHERE step <= {VALIDATION_END}
    """)

    con.execute(f"""
        COPY ({HISTORY_SQL})
        TO 'artifacts/development_features.parquet'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    summary = con.execute(f"""
        SELECT
            type,
            isFraud,
            COUNT(*) AS transactions,
            ROUND(100 * AVG(
                CASE WHEN sender_count > 0
                THEN 1.0 ELSE 0.0 END
            ), 2) AS sender_history_pct,
            ROUND(100 * AVG(
                CASE WHEN recipient_count > 0
                THEN 1.0 ELSE 0.0 END
            ), 2) AS recipient_history_pct
        FROM read_parquet(
            'artifacts/development_features.parquet'
        )
        WHERE step > {TRAIN_END}
        GROUP BY type, isFraud
        ORDER BY type, isFraud
    """).df()

    print(summary.to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()