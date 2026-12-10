"""Data contracts and validation for PaySim transactions."""

import pandas as pd
from pandas.api.types import is_numeric_dtype

TRANSACTION_TYPES = {
    "CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"
}

MONETARY_COLUMNS = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

REQUIRED_COLUMNS = {
    "step",
    "type",
    "nameOrig",
    "nameDest",
    "isFraud",
    "isFlaggedFraud",
    *MONETARY_COLUMNS,
}


def validate_transactions(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Dataset is empty")

    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Missing values detected")

    if not df["type"].isin(TRANSACTION_TYPES).all():
        raise ValueError("Invalid transaction type")

    for column in MONETARY_COLUMNS:
        values = df[column]
        if not is_numeric_dtype(values) or not values.between(
            0, float("inf"), inclusive="left"
        ).all():
            raise ValueError(f"Invalid monetary values: {column}")

    if not pd.api.types.is_integer_dtype(df["step"]) or (df["step"] < 1).any():
        raise ValueError("Invalid transaction timestamp")

    for column in ["isFraud", "isFlaggedFraud"]:
        if not df[column].isin([0, 1]).all():
            raise ValueError(f"Invalid binary label: {column}")


def load_transactions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate_transactions(df)
    return df