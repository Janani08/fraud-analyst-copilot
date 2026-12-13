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

def compare_transaction_amount(amount, history_summary):
    average = history_summary["average_amount"]
    maximum = history_summary["maximum_amount"]

    return {
        "amount_to_historical_average_ratio": (
            amount / average
            if average is not None and average > 0
            else None
        ),
        "amount_to_historical_maximum_ratio": (
            amount / maximum
            if maximum is not None and maximum > 0
            else None
        ),
        "exceeds_historical_maximum": (
            amount > maximum
            if maximum is not None
            else None
        ),
    }

def investigate_transaction(df, transaction_id):
    if transaction_id not in df.index:
        raise ValueError("Transaction not found")

    transaction = df.loc[transaction_id]
    amount = float(transaction["amount"])

    # Exclude current and future transactions.
    history = df.loc[df["step"] < transaction["step"]]

    sender_history = history.loc[
        history["nameOrig"] == transaction["nameOrig"]
    ]

    recipient_history = history.loc[
        history["nameDest"] == transaction["nameDest"]
    ]

    recipient_summary = summarize_history(recipient_history)

    return {
        "transaction_id": int(transaction_id),
        "step": int(transaction["step"]),
        "type": str(transaction["type"]),
        "amount": amount,
        "sender_history": summarize_history(sender_history),
        "recipient_history": recipient_summary,
        "sender_transactions_last_24h": int(
            (sender_history["step"] >= transaction["step"] - 24).sum()
        ),
        "recipient_transactions_last_24h": int(
            (recipient_history["step"] >= transaction["step"] - 24).sum()
        ),
        "recipient_distinct_prior_senders": int(
            recipient_history["nameOrig"].nunique()
        ),
        "recipient_history_available": not recipient_history.empty,
        "recipient_amount_comparison": compare_transaction_amount(
            amount, recipient_summary
        ),
    }