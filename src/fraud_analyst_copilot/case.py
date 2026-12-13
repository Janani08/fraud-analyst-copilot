"""Connect the investigation agent to transaction evidence."""

import argparse
import json

import joblib

from fraud_analyst_copilot.agent import build_agent, choose_tool
from fraud_analyst_copilot.explainability import explain_predictions
from fraud_analyst_copilot.features import build_case_features, build_features
from fraud_analyst_copilot.investigation import (
    investigate_transaction,
    load_evidence,
)
from fraud_analyst_copilot.llm import generate_report
from fraud_analyst_copilot.retrieval import (
    load_policies,
    retrieve_policies,
)
from fraud_analyst_copilot.storage import load_case_evidence


def collect_case_evidence(
    transactions,
    transaction_id,
    model,
    use_recipient_history=False,
):
    if transaction_id not in transactions.index:
        raise ValueError("Transaction not found")

    transaction = transactions.loc[transaction_id]

    features = (
        build_case_features(transactions, transaction_id)
        if use_recipient_history
        else build_features(transactions.loc[[transaction_id]])
    )

    score = float(model.predict_proba(features)[0, 1])

    contributions, _ = explain_predictions(model, features)

    history = investigate_transaction(
        transactions, transaction_id
    )

    return {
        "TX-001": {
            "transaction_id": int(transaction_id),
            "step": int(transaction["step"]),
            "type": str(transaction["type"]),
            "amount": float(transaction["amount"]),
        },
        "ML-001": {
            "risk_score": score,
            "calibrated_probability": False,
        },
        "HIST-001": history,
        "SHAP-001": {
            "scale": "log_odds",
            "contributions": contributions.iloc[0].to_dict(),
        },
        "LIMIT-001": {
            "synthetic_dataset": True,
            "unavailable": [
                "authentication data",
                "device information",
                "customer location",
            ],
        },
    }


def investigate_case(
    transactions,
    transaction_id,
    model,
    policies,
    selector=choose_tool,
    reporter=generate_report,
    use_recipient_history=False,
):
    evidence = collect_case_evidence(
        transactions,
        transaction_id,
        model,
        use_recipient_history=use_recipient_history,
    )

    tools = {
        "history": lambda: {
            "HIST-001": evidence["HIST-001"]
        },
        "shap": lambda: {
            "SHAP-001": evidence["SHAP-001"]
        },
        "retrieve": lambda query: retrieve_policies(
            query, policies
        ),
    }

    initial_state = {
        "evidence": {
            key: evidence[key]
            for key in ["TX-001", "ML-001", "LIMIT-001"]
        },
        "policies": [],
        "trace": [],
    }

    agent = build_agent(
        tools,
        selector=selector,
        reporter=reporter,
    )

    return agent.invoke(initial_state)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("transaction_id", type=int)
    args = parser.parse_args()

    result = investigate_case(
        (
            load_case_evidence(args.path, args.transaction_id)
            if args.path.endswith(".parquet")
            else load_evidence(args.path)
        ),
        args.transaction_id,
        joblib.load("artifacts/experiments/deeper_trees.joblib"),
        load_policies("docs/knowledge_base.json"),
        use_recipient_history=True,
    )

    print("\n--- AGENT EXECUTION TRACE ---")
    print(json.dumps(result["trace"], indent=2))

    print("\n--- INVESTIGATION REPORT ---")
    print(result["report"].model_dump_json(indent=2))