import pytest
from pydantic import ValidationError

from fraud_analyst_copilot.llm import (
    Finding,
    InvestigationReport,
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