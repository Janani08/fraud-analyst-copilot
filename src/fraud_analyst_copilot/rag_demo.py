"""Run a live, evidence-grounded fraud investigation."""

import argparse
import json

import joblib

from fraud_analyst_copilot.explainability import explain_predictions
from fraud_analyst_copilot.features import build_features
from fraud_analyst_copilot.investigation import (
    investigate_transaction,
    load_evidence,
)
from fraud_analyst_copilot.llm import generate_report
from fraud_analyst_copilot.retrieval import (
    load_policies,
    retrieve_policies,
)


def run_investigation(path, transaction_id):
    transactions = load_evidence(path)
    transaction = transactions.loc[[transaction_id]]

    model = joblib.load("artifacts/models/xgboost.joblib")
    features = build_features(transaction)

    score = float(model.predict_proba(features)[0, 1])
    contributions, _ = explain_predictions(model, features)

    evidence = {
        "TX-001": investigate_transaction(
            transactions, transaction_id
        ),
        "ML-001": {
            "risk_score": score,
            "calibrated_probability": False,
        },
        "SHAP-001": {
            "scale": "log_odds",
            "contributions": contributions.iloc[0].to_dict(),
        },
        "LIMIT-001": {
            "unavailable": [
                "authentication data",
                "device information",
                "customer location",
            ],
            "synthetic_dataset": True,
        },
    }

    policies = load_policies("docs/knowledge_base.json")

    retrieved = retrieve_policies(
        "transaction monitoring payment amount abnormal spending",
        policies,
    )

    print("\n--- RETRIEVED SOURCES ---")
    for policy in retrieved:
        print(policy["id"], policy["title"], policy["url"])

    print("\n--- INVESTIGATION EVIDENCE ---")
    print(json.dumps(evidence, indent=2))

    report = generate_report(evidence, retrieved)

    print("\n--- AI INVESTIGATION REPORT ---")
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("transaction_id", type=int)
    args = parser.parse_args()

    run_investigation(args.path, args.transaction_id)