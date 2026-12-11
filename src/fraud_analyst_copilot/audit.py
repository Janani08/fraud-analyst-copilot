"""Investigation audit records and human review decisions."""

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from fraud_analyst_copilot.llm import InvestigationReport


class AnalystReview(BaseModel):
    decision: Literal[
        "approved",
        "rejected",
        "further_investigation",
    ]
    analyst_id: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    reviewed_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )


class AuditRecord(BaseModel):
    case_id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )
    transaction_id: int
    model_version: str
    llm_model: str
    evidence: dict
    policies: list[dict]
    tool_trace: list[dict]
    report: InvestigationReport
    review: AnalystReview | None = None

    @property
    def status(self):
        if self.review is None:
            return "pending_review"

        return self.review.decision


def create_audit_record(result, model_version, llm_model):
    return AuditRecord(
        transaction_id=result["evidence"]["TX-001"]["transaction_id"],
        model_version=model_version,
        llm_model=llm_model,
        evidence=result["evidence"],
        policies=result["policies"],
        tool_trace=result["trace"],
        report=result["report"],
    )


def submit_review(record, decision, analyst_id, rationale):
    if record.review is not None:
        raise ValueError("Case already reviewed")

    review = AnalystReview(
        decision=decision,
        analyst_id=analyst_id.strip(),
        rationale=rationale.strip(),
    )

    return record.model_copy(update={"review": review})