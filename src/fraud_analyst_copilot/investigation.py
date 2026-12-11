"""Historical transaction evidence for fraud investigations."""

import pandas as pd

EVIDENCE_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
]


def load_evidence(path):
    df = pd.read_csv(path, usecols=EVIDENCE_COLUMNS)
    df.index.name = "transaction_id"
    return df


def summarize_history(history):
    return {
        "transaction_count": len(history),
        "total_amount": float(history["amount"].sum()),
        "average_amount": (
            float(history["amount"].mean())
            if not history.empty else None
        ),
        "maximum_amount": (
            float(history["amount"].max())
            if not history.empty else None
        ),
    }


def investigate_transaction(df, transaction_id):
    if transaction_id not in df.index:
        raise ValueError("Transaction not found")

    transaction = df.loc[transaction_id]

    # Exclude current and future transactions.
    history = df.loc[df["step"] < transaction["step"]]

    sender_history = history.loc[
        history["nameOrig"] == transaction["nameOrig"]
    ]

    recipient_history = history.loc[
        history["nameDest"] == transaction["nameDest"]
    ]

    return {
        "transaction_id": int(transaction_id),
        "step": int(transaction["step"]),
        "type": str(transaction["type"]),
        "amount": float(transaction["amount"]),
        "sender_history": summarize_history(sender_history),
        "recipient_history": summarize_history(recipient_history),
        "sender_transactions_last_24h": int(
            (sender_history["step"] >= transaction["step"] - 24).sum()
        ),
        "recipient_transactions_last_24h": int(
            (recipient_history["step"] >= transaction["step"] - 24).sum()
        ),
    }