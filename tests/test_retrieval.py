from pathlib import Path

import pytest

from fraud_analyst_copilot.retrieval import (
    load_policies,
    retrieve_policies,
)

POLICY_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "knowledge_base.json"
)


@pytest.mark.parametrize(
    "query, expected_id",
    [
        ("transaction monitoring normal customer activity", "EU-001"),
        ("payment amount malware device usage", "EU-002"),
        ("abnormal spending behavioral patterns", "EU-003"),
        ("payment fraud classification", "EBA-001"),
        ("emerging payment fraud patterns", "EBA-002"),
    ],
)
def test_relevant_retrieval(query, expected_id):
    policies = load_policies(POLICY_PATH)
    results = retrieve_policies(query, policies)

    assert results[0]["id"] == expected_id


def test_source_traceability():
    policies = load_policies(POLICY_PATH)

    assert len({p["id"] for p in policies}) == len(policies)

    for policy in policies:
        assert policy["source"]
        assert policy["section"]
        assert policy["url"].startswith("https://")


def test_retrieval_limit():
    policies = load_policies(POLICY_PATH)
    results = retrieve_policies(
        "transaction fraud", policies, top_k=2
    )

    assert len(results) == 2


def test_irrelevant_query():
    policies = load_policies(POLICY_PATH)

    assert retrieve_policies("astronomy telescope", policies) == []


def test_empty_query():
    assert retrieve_policies("", load_policies(POLICY_PATH)) == []