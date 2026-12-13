"""Generate a ranked fraud investigation queue."""

import duckdb
import joblib

from fraud_analyst_copilot.behavioral_features import HISTORY_SQL
from fraud_analyst_copilot.evaluate import select_threshold
from fraud_analyst_copilot.features import (
    RECIPIENT_FEATURES,
    VALIDATION_END,
    build_features,
    make_features,
)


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

def build_optimized_queue(path, model, capacity=0.01):
    with duckdb.connect() as con:
        con.execute("SET threads = 2")
        con.execute("SET memory_limit = '1GB'")

        con.read_parquet(str(path)).create_view(
            "transactions"
        )

        transactions = con.execute(f"""
            SELECT *
            FROM ({HISTORY_SQL}) AS features
            WHERE step > {VALIDATION_END}
        """).df()

    features = make_features(
        transactions, RECIPIENT_FEATURES
    )

    scores = model.predict_proba(features)[:, 1]
    scores = scores.astype("float64")

    threshold = select_threshold(scores, capacity)

    queue = transactions[
        ["transaction_id", "step", "type", "amount"]
    ].copy()

    queue["risk_score"] = scores
    queue["flagged"] = scores >= threshold

    return queue.sort_values(
        ["risk_score", "transaction_id"],
        ascending=[False, True],
    ).reset_index(drop=True)


def prepare_queue():
    model = joblib.load(
        "artifacts/experiments/deeper_trees.joblib"
    )

    queue = build_optimized_queue(
        "artifacts/transactions.parquet",
        model,
    )

    with duckdb.connect() as conn:
        conn.from_df(queue).write_parquet(
            "artifacts/alert_queue_v2.parquet",
            compression="zstd",
        )

    model.save_model("artifacts/xgboost_v2.ubj")

    print("Transactions:", len(queue))
    print("Flagged:", queue["flagged"].sum())
    print("Review rate:", queue["flagged"].mean())


if __name__ == "__main__":
    prepare_queue()