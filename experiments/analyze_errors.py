import duckdb
import joblib
import pandas as pd

from fraud_analyst_copilot.evaluate import select_threshold
from fraud_analyst_copilot.features import (
    TRAIN_END,
    VALIDATION_END,
    build_features,
)


def main():
    df = duckdb.execute(
        """
        SELECT step, type, amount, isFraud
        FROM read_parquet('artifacts/transactions.parquet')
        WHERE step > ? AND step <= ?
        """,
        [TRAIN_END, VALIDATION_END],
    ).df()

    model = joblib.load("artifacts/models/xgboost.joblib")
    df["score"] = model.predict_proba(build_features(df))[:, 1]
    threshold = select_threshold(df["score"].to_numpy(), 0.01)

    df["predicted"] = df["score"].astype("float64") >= threshold
    df["tp"] = df["predicted"] & df["isFraud"].eq(1)
    df["fp"] = df["predicted"] & df["isFraud"].eq(0)
    df["fn"] = ~df["predicted"] & df["isFraud"].eq(1)

    df["hour"] = (df["step"] - 1) % 24
    df["amount_band"] = pd.cut(
        df["amount"],
        bins=[-1, 1000, 10000, 100000, 1000000, float("inf")],
    )

    for column in ["type", "amount_band", "hour"]:
        summary = df.groupby(column, observed=True).agg(
            transactions=("isFraud", "size"),
            fraud=("isFraud", "sum"),
            tp=("tp", "sum"),
            fp=("fp", "sum"),
            fn=("fn", "sum"),
        )

        summary["recall"] = summary["tp"] / summary["fraud"]
        summary["precision"] = summary["tp"] / (
            summary["tp"] + summary["fp"]
        )

        print(f"\nERROR ANALYSIS BY {column.upper()}")
        print(summary.round(4).to_string())


if __name__ == "__main__":
    main()