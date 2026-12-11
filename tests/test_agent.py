import httpx
import pytest
from groq import BadRequestError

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

def test_empty_retrieval_rejected():
    tools = make_tools()
    tools["retrieve"] = lambda query: []

    agent = build_agent(
        tools,
        selector=lambda *args: ("retrieve", {"query": "unknown"}),
    )

    with pytest.raises(ValueError, match="No relevant regulatory guidance"):
        agent.invoke(initial_state())

def test_invalid_query_recovery():
    decisions = iter([
        ("shap", {}),
        ("retrieve", {"query": ""}),
        ("finish", {}),
    ])

    agent = build_agent(
        make_tools(),
        selector=lambda *args: next(decisions),
        reporter=lambda evidence, policies: {},
    )

    result = agent.invoke(initial_state())

    assert result["trace"][1]["arguments"]["fallback_used"] is True
    assert result["policies"]

def test_provider_tool_failure_recovery():
    def selector(state, available, required):
        if not state["trace"]:
            return "retrieve", {"query": "transaction monitoring"}

        if required:
            raise BadRequestError(
                "Invalid tool call",
                response=httpx.Response(
                    400,
                    request=httpx.Request("POST", "https://example.com"),
                ),
                body={"error": {"code": "tool_use_failed"}},
            )

        return "finish", {}

    agent = build_agent(
        make_tools(),
        selector=selector,
        reporter=lambda evidence, policies: {},
    )

    result = agent.invoke(initial_state())

    assert len(result["trace"]) == 2
    assert result["trace"][1]["tool"] == "shap"
    assert result["trace"][1]["selection_mode"] == "fallback_tool_use_failed"