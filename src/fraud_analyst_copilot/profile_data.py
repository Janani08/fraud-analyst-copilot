"""Profile raw financial transaction data."""

import argparse

import pandas as pd


def profile_data(path: str) -> None:
    df = pd.read_csv(path)

    print("\n--- DATASET DIMENSIONS ---")
    print(df.shape)

    print("\n--- COLUMN TYPES ---")
    print(df.dtypes)

    print("\n--- MISSING VALUES ---")
    print(df.isna().sum())

    print("\n--- DUPLICATE ROWS ---")
    print(df.duplicated().sum())

    print("\n--- CLASS DISTRIBUTION ---")
    print(df["isFraud"].value_counts())
    print(f"Fraud rate: {df['isFraud'].mean():.4%}")

    print("\n--- FRAUD BY TRANSACTION TYPE ---")
    print(pd.crosstab(df["type"], df["isFraud"]))

    print("\n--- TEMPORAL RANGE ---")
    print(df["step"].agg(["min", "max"]))

    print("\n--- NEGATIVE AMOUNTS ---")
    print((df["amount"] < 0).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="Path to transaction CSV")
    args = parser.parse_args()
    profile_data(args.path)
