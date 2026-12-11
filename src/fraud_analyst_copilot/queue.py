"""Generate a ranked fraud investigation queue."""

import duckdb
import joblib

from fraud_analyst_copilot.evaluate import select_threshold
from fraud_analyst_copilot.features import VALIDATION_END, build_features


def build_alert_queue(path, model, capacity=0.01):
    with duckdb.connect() as conn:
        conn.execute("SET threads = 2")
        conn.execute("SET memory_limit = '256MB'")

        transactions = conn.execute("""
            SELECT transaction_id, step, type, amount
            FROM read_parquet(?)
            WHERE step > ?
        """, [str(path), VALIDATION_END]).fetchdf()

    if transactions.empty:
        raise ValueError("No test transactions available")

    scores = model.predict_proba(
        build_features(transactions)
    )[:, 1].astype("float64")

    threshold = select_threshold(scores, capacity)

    transactions["risk_score"] = scores.astype(float)
    transactions["flagged"] = scores >= threshold

    return transactions.sort_values(
        ["risk_score", "transaction_id"],
        ascending=[False, True],
    ).reset_index(drop=True)


def prepare_queue():
    model = joblib.load("artifacts/models/xgboost.joblib")

    queue = build_alert_queue(
        "artifacts/transactions.parquet",
        model,
    )

    with duckdb.connect() as conn:
        conn.from_df(queue).write_parquet(
            "artifacts/alert_queue.parquet",
            compression="zstd",
        )

    model.save_model("artifacts/xgboost.ubj")

    print(f"Transactions scored: {len(queue):,}")
    print(f"Flagged transactions: {queue['flagged'].sum():,}")
    print(f"Review rate: {queue['flagged'].mean():.4%}")
    print("\nHighest-priority transactions:")
    print(queue.head(10).to_string(index=False))


if __name__ == "__main__":
    prepare_queue()