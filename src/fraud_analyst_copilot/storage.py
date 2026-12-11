"""Memory-efficient transaction and evidence retrieval using DuckDB."""

import duckdb


def load_case_evidence(path, transaction_id):
    with duckdb.connect() as conn:
        conn.execute("SET threads = 2")
        conn.execute("SET memory_limit = '512MB'")

        evidence = conn.execute("""
            WITH current_tx AS (
                SELECT transaction_id, step, nameOrig, nameDest
                FROM read_parquet(?)
                WHERE transaction_id = ?
            )
            SELECT
                t.transaction_id,
                t.step,
                t.type,
                t.amount,
                t.nameOrig,
                t.nameDest
            FROM read_parquet(?) AS t
            CROSS JOIN current_tx AS c
            WHERE
                t.transaction_id = c.transaction_id
                OR (
                    t.step < c.step
                    AND (
                        t.nameOrig = c.nameOrig
                        OR t.nameDest = c.nameDest
                    )
                )
            ORDER BY t.transaction_id
        """, [
            str(path),
            transaction_id,
            str(path),
        ]).fetchdf()

    if evidence.empty:
        raise ValueError("Transaction not found")

    return evidence.set_index("transaction_id")