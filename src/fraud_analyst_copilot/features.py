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