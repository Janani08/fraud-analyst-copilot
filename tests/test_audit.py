import pytest
from pydantic import ValidationError

from fraud_analyst_copilot.audit import (
    create_audit_record,
    submit_review,
)
from fraud_analyst_copilot.llm import Finding, InvestigationReport


@pytest.fixture
def record():
    result = {
        "evidence": {
            "TX-001": {"transaction_id": 123}
        },
        "policies": [{"id": "EU-001"}],
        "trace": [{"tool": "retrieve"}],
        "report": InvestigationReport(
            findings=[
                Finding(
                    statement="Transaction requires review.",
                    citations=["TX-001"],
                )
            ],
            guidance=[],
            limitations=["Synthetic data."],
        ),
    }

    return create_audit_record(
        result, "xgboost-v0.1", "openai/gpt-oss-20b"
    )


def test_pending_review(record):
    assert record.status == "pending_review"
    assert record.review is None


def test_analyst_approval(record):
    reviewed = submit_review(
        record, "approved", "analyst-01", "Evidence reviewed."
    )

    assert reviewed.status == "approved"
    assert record.status == "pending_review"
    assert reviewed.case_id == record.case_id


def test_invalid_decision(record):
    with pytest.raises(ValidationError):
        submit_review(record, "block", "analyst-01", "Risk detected")


def test_empty_rationale(record):
    with pytest.raises(ValidationError):
        submit_review(record, "approved", "analyst-01", " ")


def test_duplicate_review(record):
    reviewed = submit_review(
        record, "rejected", "analyst-01", "Insufficient evidence."
    )

    with pytest.raises(ValueError, match="already reviewed"):
        submit_review(
            reviewed, "approved", "analyst-02", "Reviewed."
        )


def test_audit_serialization(record):
    restored = type(record).model_validate_json(
        record.model_dump_json()
    )

    assert restored == record