import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from xgboost import XGBClassifier

from fraud_analyst_copilot.audit import (
    AuditRecord,
    create_audit_record,
    submit_review,
)
from fraud_analyst_copilot.case import investigate_case
from fraud_analyst_copilot.features import build_features
from fraud_analyst_copilot.llm import generate_report


@pytest.mark.parametrize(
    "statement, citation, error",
    [
        ("Transaction amount is 5000.", "TX-001", None),
        ("Transaction amount is €5000.", "TX-001", "Unsupported currency"),
        ("Transaction amount is 5000.", "TX-999", "Invalid evidence"),
    ],
)
def test_complete_workflow(statement, citation, error):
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

    policies = [{
        "id": "EU-001",
        "title": "Transaction monitoring",
        "text": "Monitor transactions for fraud risk.",
    }]

    decisions = iter([
        ("history", {}),
        ("shap", {}),
        ("retrieve", {"query": "transaction monitoring"}),
    ])

    payload = {
        "findings": [{
            "statement": statement,
            "citations": [citation],
        }],
        "guidance": [{
            "statement": "Consider transaction monitoring.",
            "citations": ["EU-001"],
        }],
        "limitations": ["Synthetic data."],
    }

    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(payload))
            )
        ]
    )

    def run_case():
        return investigate_case(
            transactions,
            2,
            model,
            policies,
            selector=lambda *args: next(decisions),
            reporter=lambda evidence, sources: generate_report(
                evidence, sources, client=client
            ),
        )

    if error:
        with pytest.raises(ValueError, match=error):
            run_case()
        return

    result = run_case()

    assert len(result["trace"]) == 3
    assert "SHAP-001" in result["evidence"]

    record = create_audit_record(
        result, "xgboost-v0.1", "test-llm"
    )

    assert record.status == "pending_review"

    reviewed = submit_review(
        record, "approved", "analyst-01", "Evidence verified."
    )

    assert reviewed.status == "approved"

    restored = AuditRecord.model_validate_json(
        reviewed.model_dump_json()
    )

    assert restored == reviewed
    client.chat.completions.create.assert_called_once()