import pytest

from fraud_analyst_copilot.agent import build_agent


def make_tools():
    return {
        "history": lambda: {"HIST-001": {"count": 5}},
        "shap": lambda: {"SHAP-001": {"amount": 2.0}},
        "retrieve": lambda query: [
            {"id": "EU-001", "text": query}
        ],
    }


def initial_state():
    return {
        "evidence": {"TX-001": {"amount": 5000}},
        "policies": [],
        "trace": [],
    }


def test_agent_execution():
    decisions = iter([
        ("history", {}),
        ("retrieve", {"query": "transaction monitoring"}),
        ("shap", {}),
    ])

    agent = build_agent(
        make_tools(),
        selector=lambda *args: next(decisions),
        reporter=lambda evidence, policies: {
            "evidence": evidence,
            "policies": policies,
        },
    )

    result = agent.invoke(initial_state())

    assert len(result["trace"]) == 3
    assert "HIST-001" in result["evidence"]
    assert "SHAP-001" in result["evidence"]
    assert result["policies"][0]["id"] == "EU-001"


def test_unauthorized_tool():
    agent = build_agent(
        make_tools(),
        selector=lambda *args: ("block_transaction", {}),
    )

    with pytest.raises(ValueError, match="Unauthorized"):
        agent.invoke(initial_state())


def test_premature_finish():
    agent = build_agent(
        make_tools(),
        selector=lambda *args: ("finish", {}),
    )

    with pytest.raises(ValueError, match="Required evidence"):
        agent.invoke(initial_state())


def test_optional_history():
    decisions = iter([
        ("shap", {}),
        ("retrieve", {"query": "risk factors"}),
        ("finish", {}),
    ])

    agent = build_agent(
        make_tools(),
        selector=lambda *args: next(decisions),
        reporter=lambda evidence, policies: {},
    )

    result = agent.invoke(initial_state())

    assert len(result["trace"]) == 2
    assert "HIST-001" not in result["evidence"]