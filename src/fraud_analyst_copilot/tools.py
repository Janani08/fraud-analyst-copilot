"""Read-only investigation tools for the fraud analyst copilot."""


def get_prior_recipient_transactions(
    transactions,
    transaction_id,
    limit=5,
):
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Limit must be an integer between 1 and 20")

    if transaction_id not in transactions.index:
        raise ValueError("Transaction not found")

    current = transactions.loc[transaction_id]

    history = transactions.loc[
        (transactions["nameDest"] == current["nameDest"])
        & (transactions["step"] < current["step"])
    ]

    ranked = (
        history[["step", "type", "amount"]]
        .rename_axis("transaction_id")
        .reset_index()
        .sort_values(
            ["amount", "transaction_id"],
            ascending=[False, True],
        )
        .head(limit)
    )

    return {
        "transaction_id": int(transaction_id),
        "total_prior_transactions": len(history),
        "returned_transactions": len(ranked),
        "ordering": "amount_descending",
        "transactions": ranked.to_dict(orient="records"),
    }