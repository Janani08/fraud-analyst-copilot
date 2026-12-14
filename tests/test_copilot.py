import json
from unittest.mock import Mock, patch

import httpx
import pandas as pd
import pytest
from groq import RateLimitError

from fraud_analyst_copilot.copilot import (
    ask_copilot,
    complete_with_retry,
    investigate_question,
)

EVIDENCE = {
    "TX-001": {
        "transaction_id": 123,
        "amount": 1000,
        "type": "CASH_OUT",
    },
}


def mock_client(answer, citations, status="answered"):
    client = Mock()

    response = client.chat.completions.create.return_value
    response.choices = [Mock()]

    response.choices[0].message.content = json.dumps({
        "answer": answer,
        "citations": citations,
        "status": status,
    })

    return client


def test_grounded_answer():
    client = mock_client(
        "The transaction amount is 1000.",
        ["TX-001"],
    )

    result = ask_copilot(
        "What is the transaction amount?",
        EVIDENCE,
        client=client,
    )

    assert result.status == "answered"
    assert result.citations == ["TX-001"]


def test_invalid_citation():
    client = mock_client(
        "The recipient has suspicious activity.",
        ["UNKNOWN-001"],
    )

    with pytest.raises(ValueError, match="Invalid citation"):
        ask_copilot(
            "Is the recipient suspicious?",
            EVIDENCE,
            client=client,
        )


def test_answer_without_citations():
    client = mock_client(
        "This transaction is suspicious.",
        [],
    )

    with pytest.raises(ValueError, match="requires evidence"):
        ask_copilot(
            "Is this suspicious?",
            EVIDENCE,
            client=client,
        )


def test_insufficient_evidence():
    client = mock_client(
        "Authentication records are unavailable.",
        [],
        status="insufficient_evidence",
    )

    result = ask_copilot(
        "Was the customer authenticated?",
        EVIDENCE,
        client=client,
    )

    assert result.status == "insufficient_evidence"


def test_conversation_context():
    client = mock_client(
        "The transaction is a cash-out.",
        ["TX-001"],
    )

    conversation = [
        {
            "role": "user",
            "content": "What is the transaction amount?",
        },
        {
            "role": "assistant",
            "content": "The amount is 1000.",
        },
    ]

    ask_copilot(
        "What type is it?",
        EVIDENCE,
        conversation=conversation,
        client=client,
    )

    arguments = (
        client.chat.completions.create.call_args.kwargs
    )

    payload = json.loads(
        arguments["messages"][1]["content"]
    )

    assert payload["conversation_history"] == conversation
    assert payload["question"] == "What type is it?"


def test_empty_question():
    with pytest.raises(ValueError, match="cannot be empty"):
        ask_copilot("   ", EVIDENCE)

@pytest.fixture
def case_transactions():
    return pd.DataFrame(
        {
            "step": [1, 2, 3],
            "type": ["TRANSFER"] * 3,
            "amount": [300, 100, 1000],
            "nameOrig": ["A", "B", "C"],
            "nameDest": ["X", "X", "X"],
        },
        index=[120, 121, 123],
    )


def routing_response(
    tool_name=None,
    arguments=None,
):
    response = Mock()
    response.choices = [Mock()]

    calls = []

    if tool_name is not None:
        call = Mock()
        call.function.name = tool_name
        call.function.arguments = json.dumps(arguments)
        calls.append(call)

    response.choices[0].message.tool_calls = calls

    return response


def test_agent_executes_history_tool(case_transactions):
    client = mock_client(
        "The largest previous transaction was 300.",
        ["RECIPIENT-TOP-1"],
    )

    final_response = (
        client.chat.completions.create.return_value
    )

    client.chat.completions.create.side_effect = [
        routing_response(
            "get_prior_recipient_transactions",
            {"limit": 1},
        ),
        final_response,
    ]

    answer, evidence = investigate_question(
        "Show me the largest previous transaction.",
        EVIDENCE,
        case_transactions,
        client=client,
    )

    records = evidence["RECIPIENT-TOP-1"]["transactions"]

    assert len(records) == 1
    assert records[0]["amount"] == 300
    assert records[0]["transaction_id"] == 120
    assert answer.citations == ["RECIPIENT-TOP-1"]
    assert "RECIPIENT-TOP-1" not in EVIDENCE


def test_agent_without_tool_call(case_transactions):
    client = mock_client(
        "The transaction amount is 1000.",
        ["TX-001"],
    )

    final_response = (
        client.chat.completions.create.return_value
    )

    client.chat.completions.create.side_effect = [
        routing_response(),
        final_response,
    ]

    answer, evidence = investigate_question(
        "What is the transaction amount?",
        EVIDENCE,
        case_transactions,
        client=client,
    )

    assert evidence == EVIDENCE
    assert answer.status == "answered"


def test_agent_rejects_unknown_tool(case_transactions):
    client = Mock()

    client.chat.completions.create.return_value = (
        routing_response("delete_transactions", {})
    )

    with pytest.raises(
        ValueError, match="Unsupported investigation tool"
    ):
        investigate_question(
            "Delete transactions.",
            EVIDENCE,
            case_transactions,
            client=client,
        )


def test_agent_rejects_excessive_limit(case_transactions):
    client = Mock()

    client.chat.completions.create.return_value = (
        routing_response(
            "get_prior_recipient_transactions",
            {"limit": 1000},
        )
    )

    with pytest.raises(ValueError, match="Limit"):
        investigate_question(
            "Show me 1000 transactions.",
            EVIDENCE,
            case_transactions,
            client=client,
        )

def make_rate_limit_error():
    return RateLimitError(
        "Rate limit exceeded",
        response=httpx.Response(
            429,
            headers={"retry-after": "1"},
            request=httpx.Request(
                "POST", "https://api.groq.com"
            ),
        ),
        body=None,
    )


def test_rate_limit_recovery():
    client = Mock()

    complete = client.chat.completions.create

    complete.side_effect = [
        make_rate_limit_error(),
        "successful response",
    ]

    with patch("fraud_analyst_copilot.copilot.time.sleep"):
        result = complete_with_retry(client)

    assert result == "successful response"
    assert complete.call_count == 2


def test_persistent_rate_limit():
    client = Mock()

    complete = client.chat.completions.create
    complete.side_effect = make_rate_limit_error()

    with patch("fraud_analyst_copilot.copilot.time.sleep"), pytest.raises(RateLimitError):
        complete_with_retry(client)

    assert complete.call_count == 2