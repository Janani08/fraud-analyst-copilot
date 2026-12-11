import pytest
from pydantic import ValidationError

from fraud_analyst_copilot.llm import (
    Finding,
    InvestigationReport,
    enforce_guardrails,
    validate_citations,
)


@pytest.fixture
def report():
    return InvestigationReport(
        findings=[
            Finding(
                statement="Transaction amount is 5000.",
                citations=["TX-001"],
            )
        ],
        guidance=[
            Finding(
                statement="Consider transaction amount.",
                citations=["EU-002"],
            )
        ],
        limitations=["Authentication data unavailable."],
    )


def test_valid_citations(report):
    result = validate_citations(
        report,
        {"TX-001": {"amount": 5000}},
        [{"id": "EU-002"}],
    )

    assert result == report


def test_fabricated_evidence(report):
    report.findings[0].citations = ["TX-999"]

    with pytest.raises(ValueError, match="Invalid evidence"):
        validate_citations(
            report,
            {"TX-001": {}},
            [{"id": "EU-002"}],
        )


def test_fabricated_policy(report):
    report.guidance[0].citations = ["EU-999"]

    with pytest.raises(ValueError, match="Invalid regulatory"):
        validate_citations(
            report,
            {"TX-001": {}},
            [{"id": "EU-002"}],
        )


def test_missing_citations():
    with pytest.raises(ValidationError):
        Finding(statement="Suspicious transaction", citations=[])


def test_invalid_report():
    with pytest.raises(ValidationError):
        InvestigationReport.model_validate_json(
            '{"decision": "block transaction"}'
        )

@pytest.mark.parametrize(
    "statement, error",
    [
        ("Transaction amount is €5000.", "Unsupported currency"),
        ("There is a 99% probability of fraud.", "Unsupported probability"),
    ],
)
def test_unsupported_claims(report, statement, error):
    report.findings[0] = Finding(
        statement=statement,
        citations=["ML-001"],
    )

    with pytest.raises(ValueError, match=error):
        enforce_guardrails(
            report,
            {"ML-001": {"risk_score": 0.99}},
            [{"id": "EU-002", "text": "Consider payment amount."}],
        )


def test_regulatory_grounding(report):
    result = enforce_guardrails(
        report,
        {"TX-001": {"amount": 5000}},
        [{"id": "EU-002", "text": "Consider payment amount."}],
    )

    assert result.guidance[0].statement == "Consider payment amount."
    assert "Human review is required before case disposition." in result.limitations


def test_missing_guidance(report):
    report.guidance = []

    with pytest.raises(ValueError, match="Regulatory guidance unavailable"):
        enforce_guardrails(report, {"TX-001": {}}, [])