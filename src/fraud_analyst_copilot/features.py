"""Leakage-aware feature engineering and chronological splitting."""

import numpy as np
import pandas as pd

from fraud_analyst_copilot.data import TRANSACTION_TYPES

TRAIN_END = 445
VALIDATION_END = 594


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=df.index)

    features["log_amount"] = np.log1p(df["amount"])

    hour = (df["step"] - 1) % 24
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    for transaction_type in sorted(TRANSACTION_TYPES):
        features[f"type_{transaction_type}"] = (
            df["type"] == transaction_type
        ).astype("int8")

    return features


def split_transactions(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "train": df.loc[df["step"] <= TRAIN_END],
        "validation": df.loc[
            (df["step"] > TRAIN_END)
            & (df["step"] <= VALIDATION_END)
        ],
        "test": df.loc[df["step"] > VALIDATION_END],
    }

RECIPIENT_FEATURES = [
    "recipient_count",
    "recipient_avg_amount",
    "recipient_max_amount",
    "recipient_count_24h",
]


def make_features(df, extra_features):
    return pd.concat(
        [
            build_features(df).astype("float32"),
            df[extra_features].astype("float32"),
        ],
        axis=1,
    )


def build_case_features(transactions, transaction_id):
    current = transactions.loc[[transaction_id]].copy()
    step = current["step"].iloc[0]
    recipient = current["nameDest"].iloc[0]

    history = transactions[
        (transactions["nameDest"] == recipient)
        & (transactions["step"] < step)
    ]

    current["recipient_count"] = len(history)
    current["recipient_avg_amount"] = history["amount"].mean()
    current["recipient_max_amount"] = history["amount"].max()
    current["recipient_count_24h"] = (
        history["step"] >= step - 24
    ).sum()

    return make_features(current, RECIPIENT_FEATURES)