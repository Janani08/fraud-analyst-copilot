"""Convert the full PaySim dataset into compressed Parquet."""

from pathlib import Path

import duckdb


def prepare_storage():
    source = Path(
        "data/raw/PS_20174392719_1491204439457_log.csv"
    )
    output = Path("artifacts/transactions.parquet")

    output.parent.mkdir(exist_ok=True)

    with duckdb.connect() as conn:
        conn.execute("SET preserve_insertion_order = true")

        conn.execute("""
            COPY (
                SELECT
                    row_number() OVER () - 1 AS transaction_id,
                    *
                FROM read_csv(?, header = true)
            )
            TO 'artifacts/transactions.parquet'
            (FORMAT PARQUET, COMPRESSION ZSTD)
        """, [str(source)])

        result = conn.execute("""
            SELECT
                COUNT(*),
                COUNT(DISTINCT transaction_id),
                SUM(isFraud),
                MIN(step),
                MAX(step)
            FROM read_parquet('artifacts/transactions.parquet')
        """).fetchone()

        print("Dataset validation:", result)

        assert result == (6362620, 6362620, 8213, 1, 743)

        case = conn.execute("""
            SELECT transaction_id, step, type, amount
            FROM read_parquet('artifacts/transactions.parquet')
            WHERE transaction_id = 6296750
        """).fetchone()

        print("Known investigation case:", case)

        assert case == (6296750, 679, "TRANSFER", 3150438.28)

    original_size = source.stat().st_size
    compressed_size = output.stat().st_size

    print(f"CSV size: {original_size / 1024**2:.2f} MiB")
    print(f"Parquet size: {compressed_size / 1024**2:.2f} MiB")
    print(f"Storage reduction: {1 - compressed_size / original_size:.2%}")


if __name__ == "__main__":
    prepare_storage()