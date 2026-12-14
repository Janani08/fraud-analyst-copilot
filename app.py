"""Fraud Analyst Copilot — interactive investigation workspace."""

import json
import os
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

import altair as alt
import duckdb
import pandas as pd
import streamlit as st
from groq import GroqError
from xgboost import XGBClassifier
from xgboost.core import XGBoostError

from fraud_analyst_copilot.case import collect_case_evidence
from fraud_analyst_copilot.copilot import investigate_question
from fraud_analyst_copilot.retrieval import load_policies
from fraud_analyst_copilot.storage import load_case_evidence

TRANSACTIONS_PATH = "artifacts/transactions.parquet"
QUEUE_PATH = "artifacts/alert_queue_v2.parquet"
MODEL_PATH = "artifacts/xgboost_v2.ubj"
MODEL_VERSION = "xgboost-v0.2"
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
TOTAL_TRANSACTIONS = 6_362_620
QUEUE_HEIGHT = 320


# Avatar artwork: Lucide user-round and bot (ISC license).
# https://lucide.dev/license
# Copyright (c) 2026 Lucide Icons and Contributors
# Permission to use, copy, modify, and/or distribute this software for any
# purpose with or without fee is hereby granted, provided that the above
# copyright notice and this permission notice appear in all copies.
# THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
# WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
# MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
# ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
# WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
# ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
# OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
ANALYST_AVATAR = """<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48"
    viewBox="-3 -3 30 30" fill="none" stroke="#E2E8F0" stroke-width="2"
    stroke-linecap="round" stroke-linejoin="round">
    <rect x="-3" y="-3" width="30" height="30" rx="7"
        fill="#162235" stroke="none"/>
    <circle cx="12" cy="7" r="4"/>
    <path d="M20 21a8 8 0 0 0-16 0"/>
</svg>"""

COPILOT_AVATAR = """<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48"
    viewBox="-3 -3 30 30" fill="none" stroke="#60A5FA" stroke-width="2"
    stroke-linecap="round" stroke-linejoin="round">
    <rect x="-3" y="-3" width="30" height="30" rx="7"
        fill="#162235" stroke="none"/>
    <path d="M12 8V4H8"/>
    <rect x="4" y="8" width="16" height="12" rx="2"/>
    <path d="M2 14h2m16 0h2M9 13v2m6-2v2"/>
</svg>"""

FEATURE_LABELS = {
    "log_amount": "Transaction amount (log scale)",
    "hour_sin": "Time of day (sine)",
    "hour_cos": "Time of day (cosine)",
    "type_CASH_OUT": "Cash-out indicator",
    "type_CASH_IN": "Cash-in indicator",
    "type_PAYMENT": "Payment indicator",
    "type_TRANSFER": "Transfer indicator",
    "type_DEBIT": "Debit indicator",
    "recipient_count": "Prior recipient transactions",
    "recipient_avg_amount": "Recipient historical average",
    "recipient_max_amount": "Recipient historical maximum",
    "recipient_count_24h": "Recipient activity in prior 24h",
}

st.set_page_config(
    page_title="Fraud Analyst Copilot",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_model():
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    model.set_params(n_jobs=2)
    return model


@st.cache_data
def load_queue():
    with duckdb.connect() as conn:
        return conn.execute(
            "SELECT * FROM read_parquet(?) "
            "ORDER BY risk_score DESC, transaction_id ASC",
            [QUEUE_PATH],
        ).fetchdf()


@st.cache_data
def load_knowledge_base():
    return load_policies("docs/knowledge_base.json")


def utc_now():
    return datetime.now(UTC).isoformat()


def format_amount(value):
    return "Not available" if value is None else f"{value:,.2f}"


def format_ratio(value):
    return "N/A" if value is None else f"{value:,.1f}×"


def open_case(transaction_id):
    transactions = load_case_evidence(
        TRANSACTIONS_PATH, transaction_id
    )
    evidence = collect_case_evidence(
        transactions,
        transaction_id,
        load_model(),
        use_recipient_history=True,
    )
    return {
        "case_id": str(uuid4()),
        "transaction_id": transaction_id,
        "opened_at": utc_now(),
        "transactions": transactions,
        "evidence": evidence,
        "turns": [],
        "reviews": [],
    }


def select_transaction(queue):
    with st.sidebar:
        st.title("Fraud Analyst Copilot")
        st.caption("Transaction intelligence · Explainable AI")
        st.divider()
        st.header("Case selection")
        mode = st.radio(
            "Investigation source",
            ["Alert queue", "Full dataset search"],
        )

        if mode == "Full dataset search":
            transaction_id = st.number_input(
                "Transaction ID",
                min_value=0,
                max_value=TOTAL_TRANSACTIONS - 1,
                value=6259967,
                step=1,
            )
            return int(transaction_id), None

        flagged_only = st.checkbox("Flagged alerts only", value=True)
        transaction_type = st.selectbox(
            "Transaction type",
            ["All", *sorted(queue["type"].unique().tolist())],
        )
        filtered = queue
        if flagged_only:
            filtered = filtered.loc[filtered["flagged"]]
        if transaction_type != "All":
            filtered = filtered.loc[filtered["type"] == transaction_type]

        st.caption(f"{len(filtered):,} matching transactions")
        if filtered.empty:
            st.info("No matching transactions.")
            return None, filtered

        transaction_id = st.selectbox(
            "Select transaction",
            filtered["transaction_id"].tolist(),
            format_func=lambda value: f"#{value}",
        )
        return int(transaction_id), filtered


def show_queue(visible, expanded):
    if visible is None:
        return
    with st.expander("Prioritized transaction queue", expanded=expanded):
        st.caption(
            f"{len(visible):,} matching transactions. Scroll within the table to browse. "
            "Select a transaction ID and click Open case in the sidebar."
        )
        st.dataframe(
            visible[["transaction_id", "step", "type", "amount", "risk_score", "flagged"]],
            height=QUEUE_HEIGHT,
            hide_index=True,
            use_container_width=True,
            column_config={
                "transaction_id": "Transaction ID",
                "step": "Simulation hour",
                "type": "Transaction type",
                "amount": st.column_config.NumberColumn("Amount", format="%.2f"),
                "risk_score": st.column_config.NumberColumn("Risk score", format="%.6f"),
                "flagged": "Flagged",
            },
        )


def shap_frame(evidence):
    frame = pd.DataFrame(
        list(evidence["SHAP-001"]["contributions"].items()),
        columns=["Feature", "Contribution"],
    )
    frame["Factor"] = frame["Feature"].map(
        lambda value: FEATURE_LABELS.get(value, value)
    )
    frame["Magnitude"] = frame["Contribution"].abs()
    frame["Direction"] = frame["Contribution"].map(
        lambda value: "Increases score" if value > 0 else (
            "Decreases score" if value < 0 else "No contribution"
        )
    )
    return frame.sort_values("Magnitude", ascending=False)


def show_shap_chart(frame):
    chart = alt.Chart(frame).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Contribution:Q", title="SHAP contribution (log-odds)"),
        y=alt.Y("Factor:N", sort=frame["Factor"].tolist(), title=None),
        color=alt.Color(
            "Direction:N",
            scale=alt.Scale(
                domain=["Increases score", "Decreases score", "No contribution"],
                range=["#b45309", "#0f766e", "#94a3b8"],
            ),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("Factor:N", title="Model factor"),
            alt.Tooltip("Contribution:Q", format=".4f"),
            alt.Tooltip("Direction:N"),
        ],
    ).properties(height=max(140, len(frame) * 28))
    st.altair_chart(chart, use_container_width=True)
    st.caption("Positive contributions increase the model score; negative contributions decrease it. They explain predictions, not causation.")


def show_overview(case, queue):
    evidence = case["evidence"]
    tx = evidence["TX-001"]
    score = evidence["ML-001"]["risk_score"]
    history = evidence["HIST-001"]
    recipient = history["recipient_history"]
    comparison = history["recipient_amount_comparison"]

    st.subheader("Transaction overview")
    left, right = st.columns(2)
    left.metric("Transaction amount", format_amount(tx["amount"]))
    right.metric("Model risk score", f"{score:.6f}")
    left, right = st.columns(2)
    left.metric("Transaction type", tx["type"])
    right.metric("Simulation hour", tx["step"])
    queue_row = queue.loc[queue["transaction_id"] == tx["transaction_id"]]
    if queue_row.empty:
        st.caption("Outside the scored alert queue. Risk score calculated for this case.")
    elif bool(queue_row.iloc[0]["flagged"]):
        st.caption("Prioritized for review in the retrospective alert queue.")
    else:
        st.caption("Scored but not prioritized in the retrospective alert queue.")
    st.caption("Model scores are not calibrated fraud probabilities. Currency is unspecified.")

    st.divider()
    st.subheader("Recipient transaction history")
    left, right = st.columns(2)
    left.metric("Previous incoming transactions", recipient["transaction_count"])
    right.metric("Incoming transactions in prior 24h", history["recipient_transactions_last_24h"])
    if history["recipient_history_available"]:
        left, right = st.columns(2)
        left.metric(
            "Relative to historical average",
            format_ratio(comparison["amount_to_historical_average_ratio"]),
        )
        right.metric(
            "Relative to historical maximum",
            format_ratio(comparison["amount_to_historical_maximum_ratio"]),
        )
        st.caption("Comparisons use only earlier simulation hours. Historical activity alone does not establish fraud or legitimacy.")
    else:
        st.info("No prior incoming transactions are recorded. Historical amount comparisons are unavailable.")

    st.divider()
    st.subheader("Main model risk factors")
    frame = shap_frame(evidence)
    show_shap_chart(frame.head(5))
    with st.expander("Full model explanation"):
        show_shap_chart(frame)
        st.dataframe(
            frame[["Factor", "Contribution", "Direction"]],
            hide_index=True,
            use_container_width=True,
        )

    with st.expander("Detailed account history"):
        sender = history["sender_history"]
        rows = [
            ("Previous transactions", sender["transaction_count"], recipient["transaction_count"]),
            ("Total amount", format_amount(sender["total_amount"]), format_amount(recipient["total_amount"])),
            ("Average amount", format_amount(sender["average_amount"]), format_amount(recipient["average_amount"])),
            ("Largest amount", format_amount(sender["maximum_amount"]), format_amount(recipient["maximum_amount"])),
            ("Transactions in prior 24h", history["sender_transactions_last_24h"], history["recipient_transactions_last_24h"]),
        ]
        st.dataframe(
            pd.DataFrame(rows, columns=["Metric", "Sender outgoing", "Recipient incoming"]).astype(str),
            hide_index=True,
            use_container_width=True,
        )
        st.write("Distinct prior senders:", history["recipient_distinct_prior_senders"])
        st.caption("Missing history means no matching earlier records in this synthetic dataset.")

    with st.expander("Investigation limitations"):
        for item in evidence["LIMIT-001"]["unavailable"]:
            st.write(f"- {item.capitalize()}")
        st.write("- Transaction purpose and customer authorization are not established by these records.")
        st.write("- Ground-truth fraud labels are not available to the copilot.")
        st.write("- This synthetic-data demonstration does not make transaction decisions.")


def show_sources(case):
    evidence = case["evidence"]
    with st.expander("Retrieved records and regulatory references"):
        extra_ids = sorted(
            set(evidence) - {"TX-001", "ML-001", "HIST-001", "SHAP-001", "LIMIT-001"}
        )
        if not extra_ids:
            st.caption("Additional records and references appear here when the copilot retrieves them.")
        for evidence_id in extra_ids:
            item = evidence[evidence_id]
            if evidence_id.startswith(("RECIPIENT-TOP-", "SENDER-TOP-")):
                account = "Recipient incoming" if evidence_id.startswith("RECIPIENT") else "Sender outgoing"
                st.write(f"**{account} transactions — {evidence_id}**")
                st.caption(f"{item['returned_transactions']} of {item['total_prior_transactions']} previous records · Largest amounts first")
                if item["transactions"]:
                    st.dataframe(pd.DataFrame(item["transactions"]), hide_index=True, use_container_width=True)
                else:
                    st.info("No previous transactions found.")
            elif evidence_id.startswith("RELATED-ALERTS-"):
                st.write(f"**Related historical alerts — {evidence_id}**")
                st.caption(f"{item['total_related_alerts']} matches · Queue coverage: simulation hours {item['queue_start_step']}–{item['queue_end_step']}")
                if item["alerts"]:
                    st.dataframe(pd.DataFrame(item["alerts"]), hide_index=True, use_container_width=True)
                else:
                    st.info("No earlier matching alerts in the available queue.")
            elif evidence_id == "REG-SEARCH":
                st.caption(f"Regulatory search: {item['query']} · {item['sources_found']} sources found")
            elif "title" in item and "text" in item:
                st.write(f"**{evidence_id} · {item['title']}**")
                st.write(item["text"])
                if item.get("url"):
                    st.markdown(f"[Open source]({item['url']})")
                if item.get("section"):
                    st.caption(item["section"])


def show_turn(turn):
    with st.chat_message("user", avatar=ANALYST_AVATAR):
        st.write(turn["question"])
    with st.chat_message("assistant", avatar=COPILOT_AVATAR):
        if "error" in turn:
            st.warning("The copilot could not complete this request. Your transaction evidence is still available. Please try asking again.")
            st.caption(f"Error: {turn['error']}")
        else:
            st.write(turn["answer"])
            if turn["citations"]:
                st.caption("Sources: " + ", ".join(turn["citations"]))
            if turn["status"] == "insufficient_evidence":
                st.caption("Insufficient evidence to establish the requested conclusion.")


def conversation_history(case):
    messages = []
    for turn in case["turns"]:
        if "error" not in turn:
            messages.extend([
                {"role": "user", "content": turn["question"]},
                {"role": "assistant", "content": turn["answer"]},
            ])
    return messages[-6:]


def show_chat(case, queue):
    st.subheader("AI investigation assistant")
    st.caption("Ask a question, explore historical transactions or request relevant regulatory guidance. Verify important findings against the evidence.")
    with st.container(height=420, border=True):
        if not case["turns"]:
            with st.chat_message("assistant", avatar=COPILOT_AVATAR):
                st.write("The transaction evidence is ready. What would you like to investigate?")
        for turn in case["turns"]:
            show_turn(turn)

    typed = st.chat_input("Ask about this investigation…", key=f"chat_{case['case_id']}", max_chars=1500)

    with st.expander("Suggested questions", expanded=not case["turns"]):
        suggested = None
        for index, question in enumerate([
            "What should I investigate first?",
            "What factors increase or decrease the model score?",
            "Show me the recipient's five largest previous incoming transactions.",
            "Are there any earlier related alerts?",
            "What regulatory guidance is relevant to transaction monitoring?",
        ]):
            if st.button(question, key=f"suggest_{case['case_id']}_{index}", use_container_width=True):
                suggested = question

    question = typed or suggested
    if question:
        turn = {"question": question, "timestamp": utc_now()}
        start = perf_counter()
        previous_ids = set(case["evidence"])
        with st.spinner("Copilot is investigating…"):
            try:
                answer, updated = investigate_question(
                    question,
                    case["evidence"],
                    case["transactions"],
                    policies=load_knowledge_base(),
                    conversation=conversation_history(case),
                    alert_queue=queue,
                )
                case["evidence"] = updated
                turn.update(answer.model_dump(mode="json"))
                turn["new_evidence_ids"] = sorted(set(updated) - previous_ids)
            except (GroqError, ValueError, TypeError, OSError, duckdb.Error) as exc:
                turn["error"] = type(exc).__name__
        turn["latency_seconds"] = round(perf_counter() - start, 3)
        case["turns"].append(turn)
        st.rerun()

    show_sources(case)


def show_review(case):
    st.divider()
    st.subheader("Human review and audit")
    reviews = case["reviews"]
    if reviews:
        latest = reviews[-1]
        st.write(f"Latest review: **{latest['decision']}** · {latest['analyst_id']}")
        st.caption(f"Recorded {latest['timestamp']} · Covers {latest['turn_count']} conversation turns")
        if latest["turn_count"] != len(case["turns"]):
            st.info("The conversation has changed since the latest review. Record an updated review if needed.")
    else:
        st.caption("Pending analyst review")

    with st.expander("Record analyst review"):
        st.caption("Review applies to this investigation, not authorization or blocking of a transaction.")
        with st.form(key=f"review_{case['case_id']}", clear_on_submit=False):
            analyst_id = st.text_input("Analyst ID", max_chars=100)
            decision = st.selectbox("Review decision", [
                "Review complete",
                "Further investigation required",
                "Escalate for specialist review",
            ])
            rationale = st.text_area("Review rationale", max_chars=3000)
            if st.form_submit_button("Record review"):
                if not analyst_id.strip() or not rationale.strip():
                    st.error("Analyst ID and rationale are required.")
                else:
                    reviews.append({
                        "analyst_id": analyst_id.strip(),
                        "decision": decision,
                        "rationale": rationale.strip(),
                        "timestamp": utc_now(),
                        "turn_count": len(case["turns"]),
                        "evidence_ids": sorted(case["evidence"]),
                    })
                    st.rerun()

    audit = {
        "schema_version": "2.0",
        "case_id": case["case_id"],
        "transaction_id": case["transaction_id"],
        "opened_at": case["opened_at"],
        "exported_at": utc_now(),
        "model_version": MODEL_VERSION,
        "llm_model": LLM_MODEL,
        "evidence": case["evidence"],
        "conversation": case["turns"],
        "reviews": reviews,
    }
    st.download_button(
        "Download case audit record",
        data=json.dumps(audit, indent=2, ensure_ascii=False),
        file_name=f"case_{case['case_id']}.json",
        mime="application/json",
    )
    st.caption("Case history is session-local. Export the audit before switching cases or closing the app.")


# Style only the sidebar primary action; preserve the rest of the theme.
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] button[kind="primary"]:not(:disabled),
    [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:not(:disabled) {
        background-color: #DC2626;
        border: 1px solid #DC2626;
        color: #FFFFFF;
        font-weight: 600;
    }
    [data-testid="stSidebar"] button[kind="primary"]:not(:disabled):hover,
    [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:not(:disabled):hover {
        background-color: #B91C1C;
        border-color: #B91C1C;
        color: #FFFFFF;
    }
    [data-testid="stSidebar"] button[kind="primary"]:focus-visible,
    [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:focus-visible {
        outline: 2px solid #FCA5A5;
        outline-offset: 3px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Welcome, analyst")
st.caption("Review prioritized transactions, explore the evidence and investigate with your AI copilot.")

try:
    queue = load_queue()
except (OSError, duckdb.Error) as exc:
    st.error(f"Alert queue unavailable ({type(exc).__name__}). Check the local model artifacts.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total transactions", f"{TOTAL_TRANSACTIONS:,}")
col2.metric("Scored transactions", f"{len(queue):,}")
col3.metric("Prioritized alerts", f"{queue['flagged'].sum():,}")
col4.metric("Review rate", f"{queue['flagged'].mean():.2%}")

selected_id, visible = select_transaction(queue)
case = st.session_state.get("workspace")
with st.sidebar:
    same_case = case is not None and case["transaction_id"] == selected_id
    if st.button(
        "Case open" if same_case else "Open case",
        type="primary",
        disabled=selected_id is None or same_case,
        use_container_width=True,
    ):
        with st.spinner("Loading transaction evidence…"):
            try:
                case = open_case(selected_id)
                st.session_state["workspace"] = case
                st.rerun()
            except (ValueError, KeyError, OSError, duckdb.Error, XGBoostError) as exc:
                st.error(f"Could not open selected case ({type(exc).__name__}).")
    if case is not None and case["transaction_id"] != selected_id:
        st.caption(f"Case #{case['transaction_id']} is still open. Open the selected case to switch; export the current case first if needed.")
    st.divider()
    st.caption(f"ML model: {MODEL_VERSION} · LLM: {LLM_MODEL}")
    st.caption("PaySim synthetic transaction data. Human oversight required.")

show_queue(visible, expanded=case is None)
if case is None:
    st.info("Select a transaction, then click Open case in the sidebar to begin your investigation.")
    st.stop()

st.divider()
st.header(f"Investigation · #{case['transaction_id']}")
st.caption(f"Case ID: {case['case_id']}")
left, right = st.columns([1, 1], gap="large")
with left:
    show_overview(case, queue)
with right:
    show_chat(case, queue)
show_review(case)
