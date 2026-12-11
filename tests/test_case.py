import pandas as pd
from xgboost import XGBClassifier

from fraud_analyst_copilot.case import investigate_case
from fraud_analyst_copilot.features import build_features


def test_integrated_investigation():
    transactions = pd.DataFrame({
        "step": [1, 2, 3, 4],
        "type": ["PAYMENT", "DEBIT", "TRANSFER", "CASH_OUT"],
        "amount": [100.0, 200.0, 5000.0, 9000.0],
        "nameOrig": ["A"] * 4,
        "nameDest": ["B"] * 4,
    })

    model = XGBClassifier(
        n_estimators=5, n_jobs=2, random_state=42
    )
    model.fit(build_features(transactions), [0, 0, 1, 1])

    decisions = iter([
        ("history", {}),
        ("shap", {}),
        ("retrieve", {"query": "transaction monitoring"}),
    ])

    policies = [{
        "id": "EU-001",
        "title": "Transaction monitoring",
        "text": "Monitor transactions for fraud risk.",
    }]

    result = investigate_case(
        transactions,
        2,
        model,
        policies,
        selector=lambda *args: next(decisions),
        reporter=lambda evidence, policies: {},
    )

    assert len(result["trace"]) == 3
    assert "SHAP-001" in result["evidence"]
    assert result["policies"][0]["id"] == "EU-001"
    assert (
        result["evidence"]["HIST-001"]
        ["sender_history"]["transaction_count"] == 2
    )