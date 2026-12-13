"""Fraud Analyst Copilot — interactive investigation workspace."""

import os

import duckdb
import pandas as pd
import streamlit as st
from groq import APIError
from xgboost import XGBClassifier

from fraud_analyst_copilot.audit import create_audit_record, submit_review
from fraud_analyst_copilot.case import investigate_case
from fraud_analyst_copilot.retrieval import load_policies
from fraud_analyst_copilot.storage import load_case_evidence

TRANSACTIONS_PATH = "artifacts/transactions.parquet"
QUEUE_PATH = "artifacts/alert_queue_v2.parquet"
MODEL_PATH = "artifacts/xgboost_v2.ubj"

MODEL_VERSION = "xgboost-v0.2"
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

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
            "SELECT * FROM read_parquet(?)",
            [QUEUE_PATH],
        ).fetchdf()


@st.cache_data
def load_knowledge_base():
    return load_policies("docs/knowledge_base.json")


st.title("Fraud Analyst Copilot")
st.caption(
    "Explainable ML · Agentic AI · Regulatory retrieval · Human oversight"
)

st.sidebar.header("About")
st.sidebar.write(
    "AI-assisted investigation of synthetic financial "
    "transactions using the PaySim dataset."
)
st.sidebar.write(f"ML model: {MODEL_VERSION}")
st.sidebar.write(f"LLM: {LLM_MODEL}")
st.sidebar.info(
    "Research prototype. No autonomous transaction decisions."
)

queue = load_queue()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total transactions", "6,362,620")
col2.metric("Scored transactions", f"{len(queue):,}")
col3.metric("Flagged alerts", f"{queue['flagged'].sum():,}")
col4.metric("Review rate", f"{queue['flagged'].mean():.2%}")

st.divider()

st.subheader("Transaction selection")

mode = st.radio(
    "Investigation source",
    ["Alert queue", "Full dataset search"],
    horizontal=True,
)

if mode == "Alert queue":
    col1, col2 = st.columns(2)

    flagged_only = col1.checkbox(
        "Flagged transactions only",
        value=True,
    )

    transaction_type = col2.selectbox(
        "Transaction type",
        ["All"] + sorted(queue["type"].unique().tolist()),
    )

    filtered = queue.copy()

    if flagged_only:
        filtered = filtered.loc[filtered["flagged"]]

    if transaction_type != "All":
        filtered = filtered.loc[
            filtered["type"] == transaction_type
        ]

    st.caption(f"{len(filtered):,} matching transactions")

    if filtered.empty:
        st.info("No matching transactions.")
        st.stop()

    page_size = 25
    pages = (len(filtered) + page_size - 1) // page_size

    page = st.number_input(
        "Page",
        min_value=1,
        max_value=pages,
        value=1,
        key=f"page_{flagged_only}_{transaction_type}",
    )

    start = (page - 1) * page_size
    visible = filtered.iloc[start:start + page_size]

    st.dataframe(
        visible,
        hide_index=True,
        use_container_width=True,
        column_config={
            "risk_score": st.column_config.NumberColumn(
                "Risk score",
                format="%.6f",
            ),
            "amount": st.column_config.NumberColumn(
                "Amount",
                format="%.2f",
            ),
        },
    )

    transaction_id = st.selectbox(
        "Select transaction ID",
        visible["transaction_id"].tolist(),
    )

else:
    transaction_id = st.number_input(
        "Enter transaction ID",
        min_value=0,
        max_value=6362619,
        value=6296750,
        step=1,
    )

st.caption(
    "Risk scores are not calibrated fraud probabilities. "
    "Dataset currency is unspecified."
)

if st.button(
    "Run AI investigation",
    type="primary",
):
    with st.spinner("Investigating transaction..."):
        try:
            transactions = load_case_evidence(
                TRANSACTIONS_PATH,
                int(transaction_id),
            )

            result = investigate_case(
                transactions,
                int(transaction_id),
                load_model(),
                load_knowledge_base(),
                use_recipient_history=True,
            )

            st.session_state["audit_record"] = create_audit_record(
                result,
                MODEL_VERSION,
                LLM_MODEL,
            )

        except (APIError, ValueError, OSError, duckdb.Error) as exc:
            st.error(
                f"Investigation could not be completed "
                f"({type(exc).__name__}). "
                "Please try again."
            )

record = st.session_state.get("audit_record")

if record is not None:
    st.divider()
    st.header(f"Investigation — {record.transaction_id}")
    st.caption(f"Case ID: {record.case_id}")

    transaction = record.evidence["TX-001"]
    risk_score = record.evidence["ML-001"]["risk_score"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Risk score", f"{risk_score:.6f}")
    col2.metric("Transaction amount", f"{transaction['amount']:,.2f}")
    col3.metric("Transaction type", transaction["type"])

    report_tab, shap_tab, history_tab, trace_tab = st.tabs([
        "Investigation report",
        "Model explanation",
        "Historical evidence",
        "Execution trace",
    ])

    with report_tab:
        st.subheader("Findings")

        for finding in record.report.findings:
            st.write(finding.statement)
            st.caption(
                "Evidence: " + ", ".join(finding.citations)
            )

        st.subheader("Regulatory guidance")

        sources = {
            policy["id"]: policy
            for policy in record.policies
        }

        for finding in record.report.guidance:
            st.write(finding.statement)

            for citation in finding.citations:
                source = sources[citation]
                st.markdown(
                    f"[{citation}: {source['title']}]"
                    f"({source['url']})"
                )
                st.caption(source["section"])

        st.subheader("Limitations")

        for limitation in record.report.limitations:
            st.write(f"• {limitation}")

    with shap_tab:
        st.subheader("Feature contributions")

        shap = record.evidence.get("SHAP-001")

        if shap:
            contributions = pd.DataFrame(
                list(shap["contributions"].items()),
                columns=["Feature", "Contribution"],
            )

            st.bar_chart(
                contributions.set_index("Feature")
            )

            st.caption(
                "SHAP contributions are expressed in log-odds. "
                "Positive values increase the model score; "
                "negative values decrease it."
            )

            st.dataframe(
                contributions,
                hide_index=True,
            )

    with history_tab:
        history = record.evidence.get("HIST-001")

        if history:
            st.json(history)
        else:
            st.info(
                "The agent did not request historical evidence."
            )

    with trace_tab:
        for index, event in enumerate(record.tool_trace, start=1):
            with st.expander(
                f"{index}. {event['tool']} — {event['status']}"
            ):
                st.json(event)

    st.divider()
    st.subheader("Human review")
    st.write(f"Status: **{record.status}**")
    st.caption(
        "Review decisions apply to the investigation report, "
        "not authorization of the financial transaction."
    )

    if record.review is None:
        with st.form(key=f"review_{record.case_id}"):
            analyst_id = st.text_input("Analyst ID")

            decision = st.selectbox(
                "Review decision",
                [
                    "approved",
                    "rejected",
                    "further_investigation",
                ],
            )

            rationale = st.text_area("Review rationale")

            submitted = st.form_submit_button(
                "Submit review"
            )

            if submitted:
                try:
                    st.session_state["audit_record"] = submit_review(
                        record,
                        decision,
                        analyst_id,
                        rationale,
                    )
                    st.rerun()

                except ValueError:
                    st.error(
                        "Analyst ID and rationale are required."
                    )

    else:
        st.success("Analyst review recorded.")
        st.json(record.review.model_dump(mode="json"))

    st.download_button(
        "Download investigation audit record",
        data=record.model_dump_json(indent=2),
        file_name=f"case_{record.case_id}.json",
        mime="application/json",
    )